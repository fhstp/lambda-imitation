"""Next-hit memory control and fitted Retrace diagnostics on fixed Battleship replay."""

import argparse
from functools import partial
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from lambda_imitation.actor_critic import Head, retrace_targets
from lambda_imitation.envs.battleship import Battleship
from lambda_imitation.utils import RecurrentFeatureExtractor, battleship_projection

from _battleship_values import draw_boards, exact_values, layout_groups, load_prior
from _flash_critics import ATOMS, SUPPORT, FlashCritic, categorical_mean, two_hot


GAMMA, TAU, LR = 0.99, 0.005, 1e-3
PROBES = ("td0", "ungated", "previous_hit", "previous_miss")
LAGS = (0.0, 0.85, 0.85, 0.85)
GAPS = {"ungated": (1, 0), "previous_hit": (2, 0), "previous_miss": (3, 0), "opposite_gates": (2, 3)}
MC_WARM_START_MAX_RMSE = 4.0  # Validation, in raw reward units; a launch criterion, not a calibration pass.


class Episodes(NamedTuple):
    """Time-major complete episodes padded after their first terminal."""

    observations: jax.Array
    actions: jax.Array
    rewards: jax.Array
    dones: jax.Array
    next_hit: jax.Array
    valid: jax.Array
    behavior_probability: jax.Array


def collect_replay(env, count, board_seed, action_seed, *, boards=None):
    """Uniform-legal shots; save only public transitions and propensities."""
    params = env.default_params
    rng = np.random.default_rng(action_seed)
    shots = np.stack([rng.permutation(env.num_actions) for _ in range(count)])

    def episode(key, actions, board):
        keys = jax.random.split(key, env.num_actions + 1)
        obs, state = env.reset_env(keys[0], params)
        if board is not None:
            state = state.replace(board=board)
            obs = env.get_obs(state, params)

        def step(carry, inputs):
            obs, state, valid = carry
            key, action = inputs
            # Public step() would replace the terminal hit with the reset observation.
            after, state, reward, done, _ = env.step_env(key, state, action, params)
            row = Episodes(jnp.where(valid, obs, 0), jnp.where(valid, action, -1),
                           jnp.where(valid, reward, 0), valid & done, jnp.where(valid, after[0], 0),
                           valid, jnp.where(valid, 1 / jnp.maximum(1, obs[1:].sum()), 0))
            return (after, state, valid & ~done), row

        return jax.lax.scan(step, (obs, state, jnp.bool_(True)), (keys[1:], actions))[1]

    keys = jax.random.split(jax.random.key(board_seed), count)
    return jax.jit(jax.vmap(episode, in_axes=(0, 0, None if boards is None else 0), out_axes=1))(
        keys, jnp.asarray(shots, jnp.int32), boards)


def shift(x):
    return jnp.concatenate((jnp.zeros_like(x[:1]), x[:-1]))


def prepare(replay):
    obs, valid = replay.observations, replay.valid
    legal = obs[..., 1:].astype(bool)
    taken = jax.nn.one_hot(replay.actions, legal.shape[-1]) * valid[..., None]
    previous = shift(taken) * (valid & ~shift(replay.dones))[..., None]
    target = legal / jnp.maximum(1, legal.sum(-1, keepdims=True))
    return {
        "obs": obs[..., :1], "previous": previous, "public": jnp.concatenate((obs, previous), axis=-1),
        "known_hits": shift(jnp.cumsum(taken * replay.next_hit[..., None], axis=0)),
        "older": valid[..., None] & ~legal & (previous == 0),
        "taken": taken, "policy": target,
        "ratios": (target * taken).sum(-1) / jnp.where(valid, replay.behavior_probability, 1),
        "valid": valid, "dones": replay.dones | ~valid, "rewards": replay.rewards, "next_hit": replay.next_hit,
    }


def average(x, mask, axis=None):
    return (x * mask).sum(axis) / jnp.maximum(1, mask.sum(axis))


def gates(data):
    hit = data["obs"][..., 0]
    return jnp.stack((jnp.ones_like(hit), jnp.ones_like(hit), hit, 1 - hit))


def probe_targets(values, data):
    """Single-value heads per probe after twin reduction; shapes (probe,T,B,A)."""
    taken = (values * data["taken"]).sum(-1)
    v = (values * data["policy"]).sum(-1)
    rewards = data["rewards"] / values.shape[-1]
    target = jax.vmap(lambda q, v, lam, g: retrace_targets(
        q, v, rewards, data["dones"], data["ratios"], GAMMA, lam, gate=g
    ))(taken, v, jnp.asarray(LAGS), gates(data))
    next_v = jnp.concatenate((v[:, 1:], jnp.zeros_like(v[:, :1])), axis=1)
    td_error = rewards + GAMMA * (~data["dones"]) * next_v - taken
    return target, td_error


def monte_carlo_returns(data):
    """Discounted complete returns, without bootstrapping or ratio correction."""
    rewards = data["rewards"] / data["taken"].shape[-1]
    zero = jnp.zeros_like(rewards)
    return retrace_targets(zero, zero, rewards, data["dones"], jnp.ones_like(rewards), GAMMA, 1.0)


def exact_q_scores(values, data, reference, *, by_shot=False):
    error = values.shape[-1] * values - reference
    policy, valid = data["policy"], data["valid"]
    legal_bias = (error * policy).sum(-1)
    result = {
        "exact_q_rmse_legal": jnp.sqrt(average((error**2 * policy).sum(-1), valid, axis=(-2, -1))),
        "exact_q_bias_legal": average(legal_bias, valid, axis=(-2, -1)),
        "exact_q_rmse_taken": jnp.sqrt(average(((error * data["taken"]).sum(-1))**2, valid, axis=(-2, -1))),
    }
    if by_shot:
        result["exact_q_bias_legal_by_shot"] = average(legal_bias, valid, axis=-1)
    return result


def squared_gaps(taken, valid, actions):
    return {name: (actions**2) * average((taken[a] - taken[b])**2, valid) for name, (a, b) in GAPS.items()}


def oracle_trace_stats(reference, data):
    """Realized target noise at the exact population fixed point."""
    actions = reference.shape[-1]
    values = jnp.broadcast_to(reference / actions, (len(PROBES), *reference.shape))
    targets, _ = probe_targets(values, data)
    error = np.asarray(actions * targets - (reference * data["taken"]).sum(-1))
    valid = np.asarray(data["valid"])
    mean = average(error, valid, axis=(-2, -1))
    sizes = valid.sum(axis=0)
    episode_errors = (error * valid).sum(axis=1) - mean[:, None] * sizes
    return {
        "sample_target_mean_error": mean.tolist(),
        "sample_target_rms_error": np.sqrt(average(error**2, valid, axis=(-2, -1))).tolist(),
        "sample_mean_episode_se": (episode_errors.std(axis=1, ddof=1) / (np.sqrt(len(sizes)) * sizes.mean())).tolist()
        if len(sizes) > 1 else None,
    }


def support_metrics(data):
    """Counts by shot index and row-major action; exclude root trace entries."""
    eligible = data["valid"].at[0].set(False)
    coefficients = gates(data) * jnp.asarray(LAGS)[:, None, None] * jnp.minimum(1, data["ratios"])
    keep = (coefficients > 0) & eligible

    def counts(take):
        return jnp.einsum("ptb,tba->pta", take, data["taken"]).astype(int).tolist()

    valid = data["valid"]
    return {
        "shots_by_depth_action": data["taken"].sum(axis=1).astype(int).tolist(),
        "mean_behavior_return": float(data["rewards"].sum(axis=0).mean()),
        "mean_ratio": float(average(data["ratios"], valid)),
        "clipped_ratio_fraction": float(average(data["ratios"] > 1, valid)),
        "gate_passes_by_probe_depth_action": counts(keep),
        "gated_hits_by_probe_depth_action": counts(keep & (data["next_hit"] == 1)),
        "gated_terminals_by_probe_depth_action": counts(keep & data["dones"]),
        "mean_forward_trace_mass_by_probe": [
            float(average(retrace_targets(jnp.zeros_like(data["rewards"]), jnp.zeros_like(data["rewards"]),
                                          valid.astype(jnp.float32), data["dones"], data["ratios"],
                                          GAMMA, lag, gate=gate), valid))
            for lag, gate in zip(LAGS, gates(data))
        ],
    }


def make_fit(loss, steps, batch_size, *, ema=False, validation_score=None):
    optimizer = optax.adam(LR)
    grad = jax.grad(loss)
    brier = jax.jit(validation_score) if validation_score is not None else None

    @partial(jax.jit, static_argnames="length")
    def advance(carry, data, length):
        def update(carry, _):
            params, target, state, rng = carry
            rng, key = jax.random.split(rng)
            idx = jax.random.randint(key, (batch_size,), 0, data["valid"].shape[1])
            batch = jax.tree.map(lambda x: x[:, idx], data)
            updates, state = optimizer.update(grad(params, target, batch), state, params)
            params = optax.apply_updates(params, updates)
            target = optax.incremental_update(params, target, TAU) if ema else None
            return (params, target, state, rng), None

        return jax.lax.scan(update, carry, None, length=length)[0]

    def fit(params, data, rng, validation=None, *, observe=None):
        carry = params, params if ema else None, optimizer.init(params), rng
        if validation is None and observe is None:
            return advance(carry, data, steps)[0], None

        # Keep optimizer and EMA state across checks. Selection ties keep the earlier checkpoint.
        stride = (steps + 3) // 4
        history, best, selected, last = [], params, 0, 0
        best_score = float("inf")
        for step in (0, *range(stride, steps, stride), steps):
            if step != last:
                carry = advance(carry, data, step - last)
            last = step
            current = carry[0]
            if observe is not None:
                observe(step, current)
            if validation is None:
                continue
            score = float(brier(current, validation))
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite validation Brier at update {step}")
            history.append({"update": step, "train_brier": float(brier(current, data)), "validation_brier": score})
            if score < best_score:
                best, selected, best_score = current, step, score
        if validation is None:
            return carry[0], None
        return best, {"selected_update": selected, "curve": history}

    return fit


def repeat_probes(twins):
    return jax.tree.map(lambda x: jnp.repeat(x, len(PROBES), axis=0), twins)


def bootstrap_audit(args, splits, reference_values, init_twins, all_values, critic_loss, fit_mc):
    train = splits["train"]
    mc_train = {**train, "mc_return": monte_carlo_returns(train)}
    warm_fits = {name: make_fit(partial(critic_loss, twin_mean=(name == "mean")),
                               args.critic_updates, args.batch_size, ema=True)
                 for name in ("min", "mean")}

    @jax.jit
    def score(params, data, reference):
        twins = all_values(params, data)
        result = {}
        for readout, values in (("mean", twins.mean(axis=1)), ("min", twins.min(axis=1))):
            result[readout] = exact_q_scores(values, data, reference, by_shot=True)
            if values.shape[0] == len(PROBES):
                taken = (values * data["taken"]).sum(-1)
                result[readout]["squared_gaps_reward_units"] = squared_gaps(taken, data["valid"], values.shape[-1])
        return result

    def evaluate(params, split):
        return jax.tree.map(lambda x: np.asarray(x).tolist(), score(params, splits[split], reference_values[split]))

    def observed_fit(fit, params, data, key):
        curve = []

        def observe(update, current):
            curve.append({"update": update, "validation": evaluate(current, "validation")})

        params, _ = fit(params, data, key, observe=observe)
        return params, {"curve": curve, "train": evaluate(params, "train"), "heldout": evaluate(params, "heldout")}

    results = []
    for seed in range(args.seed, args.seed + args.num_seeds):
        keys = jax.random.split(jax.random.key(seed), 7)
        twins, mc = observed_fit(fit_mc, init_twins(keys[3]), mc_train, jax.random.fold_in(keys[6], 0))
        rmse = mc["curve"][-1]["validation"]["mean"]["exact_q_rmse_legal"][0]
        ready = rmse <= MC_WARM_START_MAX_RMSE
        print(f"{seed} Monte Carlo validation exact-Q RMSE {rmse:.3f}; "
              f"{'running' if ready else 'skipping'} warm-start Retrace", flush=True)
        warm = {}
        if ready:
            start = repeat_probes(twins)
            for name, fit in warm_fits.items():
                _, warm[name] = observed_fit(fit, start, train, keys[6])
        results.append({"seed": seed, "memory": "full_history", "monte_carlo": mc, "warm_retrace": warm})
    return results


def run_experiment(args, splits, reference_values):
    train = splits["train"]
    validation = splits.get("validation")
    actions = train["taken"].shape[-1]
    width = args.width
    flash = args.critic_fit == "flashsac"
    memory_width = max(width, actions)
    feature_dim = train["public"].shape[-1] + memory_width

    def encoder(key):
        return RecurrentFeatureExtractor(1, battleship_projection(width), "gru", width, actions, rngs=nnx.Rngs(key))

    def head(key, outputs=actions, *, layer_norm=False):
        return Head(feature_dim, (width,), outputs, layer_norm=layer_norm, rngs=nnx.Rngs(key))

    def critic(key):
        return FlashCritic(feature_dim, width, actions, rngs=nnx.Rngs(key)) if flash else head(key, layer_norm=True)

    seed_key = jax.random.key(0)
    critic_graph = nnx.graphdef(critic(seed_key))

    def init_twins(key):
        twins = [nnx.state(critic(k), nnx.Param) for k in jax.random.split(key, 2)]
        return jax.tree.map(lambda a, b: jnp.stack((a, b))[None], *twins)

    def features(data, memory):
        pad = ((0, 0), (0, 0), (0, memory_width - memory.shape[-1]))
        return jnp.concatenate((data["public"], jnp.pad(memory, pad)), axis=-1)

    @jax.jit
    def recurrent(params, data):
        model = nnx.merge(encoder_graph, params)

        def step(carry, inputs):
            obs, prev, done = inputs
            carry, value = model(carry, obs, prev)
            return jnp.where(done[:, None], 0, carry), value

        carry = model.initialize_carry(data["valid"].shape[1])
        _, memory = jax.lax.scan(step, carry, (data["obs"], data["previous"], data["dones"]))
        return features(data, memory)

    def next_hit_logits(params, data):
        memory, decoder = params
        logits = nnx.merge(hit_graph, decoder)(recurrent(memory, data))
        return (logits * data["taken"]).sum(-1)

    def next_hit_loss(params, _, data):
        return average(optax.sigmoid_binary_cross_entropy(next_hit_logits(params, data), data["next_hit"]),
                       data["valid"])

    @jax.jit
    def next_hit_brier(params, data):
        return average((jax.nn.sigmoid(next_hit_logits(params, data)) - data["next_hit"])**2, data["valid"])

    def readout_scores(params, data):
        shot, recall = jnp.split(nnx.merge(readout_graph, params)(data["features"]), 2, axis=-1)
        shot = (shot * data["taken"]).sum(-1)
        result = {}
        for name, logits, truth, mask in (
            ("next_hit", shot, data["next_hit"], data["valid"]),
            ("older_shots", recall, data["known_hits"], data["older"]),
        ):
            result[f"{name}_nll"] = average(optax.sigmoid_binary_cross_entropy(logits, truth), mask)
            result[f"{name}_brier"] = average((jax.nn.sigmoid(logits) - truth)**2, mask)
        return result

    def readout_loss(params, _, data):
        scores = readout_scores(params, data)
        return scores["next_hit_nll"] + scores["older_shots_nll"]

    def critic_outputs(params, data):
        return nnx.merge(critic_graph, params)(data["features"])

    def all_values(params, data):
        if flash:
            twins = jax.vmap(lambda p: categorical_mean(critic_outputs(p, data)))
            # Reduce the logits one probe at a time on the complete replay.
            return jax.lax.map(twins, params)
        return jax.vmap(jax.vmap(lambda p: critic_outputs(p, data)))(params)

    def critic_loss(params, target, data, *, twin_mean=False):
        if target is None:
            fitted = data["mc_return"][None]
        else:
            twins = all_values(target, data)
            fitted, _ = probe_targets(twins.mean(axis=1) if twin_mean else twins.min(axis=1), data)
        fitted = jax.lax.stop_gradient(fitted[:, None])
        if flash:
            def taken_logits(p):
                logits = critic_outputs(p, data)
                action = jnp.argmax(data["taken"], axis=-1)
                return jnp.take_along_axis(logits, action[..., None, None], axis=-2).squeeze(-2)

            logits = jax.vmap(jax.vmap(taken_logits))(params)
            loss = optax.softmax_cross_entropy(logits, two_hot(fitted))
        else:
            taken = (all_values(params, data) * data["taken"]).sum(-1)
            loss = optax.huber_loss(taken, fitted)
        return average(loss, data["valid"], axis=(-2, -1)).sum(axis=0).mean()

    compare_warm = args.warm_memory_comparison
    if args.mc_warm_start_updates is not None:
        fit_mc = make_fit(critic_loss, args.mc_warm_start_updates, args.batch_size)
        if not compare_warm:
            fixed = {split: {**data, "features": features(data, data["known_hits"])} for split, data in splits.items()}
            return bootstrap_audit(args, fixed, reference_values, init_twins, all_values, critic_loss, fit_mc)
        mc_return = monte_carlo_returns(train)

    encoder_graph = nnx.graphdef(encoder(seed_key))
    hit_graph = nnx.graphdef(head(seed_key))
    readout_graph = nnx.graphdef(head(seed_key, 2 * actions))
    fit_memory = make_fit(next_hit_loss, args.prediction_updates, args.batch_size, validation_score=next_hit_brier)
    fit_readout = make_fit(readout_loss, args.prediction_updates, args.batch_size,
                           validation_score=lambda params, data: readout_scores(params, data)["next_hit_brier"])
    fit_critics = make_fit(partial(critic_loss, twin_mean=compare_warm), args.critic_updates, args.batch_size, ema=True)

    @jax.jit
    def score(readout, critics, data, reference):
        values = all_values(critics, data).min(axis=1)
        taken = (values * data["taken"]).sum(-1)
        targets, td_error = probe_targets(values, data)
        valid = data["valid"]
        incoming = valid.at[0].set(False)
        coefficients = jnp.asarray(LAGS)[:, None, None] * gates(data) * jnp.minimum(1, data["ratios"])
        retained = incoming & (coefficients > 0)
        centered_td = td_error - average(td_error, retained, axis=(-2, -1))[:, None, None]
        result = {
            **readout_scores(readout, data), "squared_gaps_reward_units": squared_gaps(taken, valid, actions),
            "retrace_target_rms_reward_units": actions * jnp.sqrt(average((targets - taken)**2, valid, axis=(-2, -1))),
            "retained_td_rms_reward_units": actions * jnp.sqrt(average((coefficients * td_error)**2, incoming,
                                                                        axis=(-2, -1))),
            "gated_td_std_reward_units": actions * jnp.sqrt(average(centered_td**2, retained, axis=(-2, -1))),
        }
        if flash:
            clipped = (targets < SUPPORT[0]) | (targets > SUPPORT[1])
            result["categorical_target_clipped_fraction"] = average(clipped, valid, axis=(-2, -1))
        if reference is not None:
            result.update(exact_q_scores(values, data, reference))
        return result

    memories = ("full_history", "untrained_gru", "next_hit_gru")
    if not compare_warm:
        memories = ("memoryless", *memories)
    results = []
    for seed in range(args.seed, args.seed + args.num_seeds):
        encoder_key, hit_key, readout_key, twin_key, memory_batch, readout_batch, critic_batch = jax.random.split(
            jax.random.key(seed), 7)
        initial = nnx.state(encoder(encoder_key), nnx.Param)
        joint, memory_selection = fit_memory((initial, nnx.state(head(hit_key), nnx.Param)),
                                              train, memory_batch, validation)
        trained, _ = joint
        readout_start = nnx.state(head(readout_key, 2 * actions), nnx.Param)
        twins = init_twins(twin_key)
        for name in memories:
            if name in ("untrained_gru", "next_hit_gru"):
                param = initial if name == "untrained_gru" else trained
                encoded = {split: recurrent(param, data) for split, data in splits.items()}
            else:
                encoded = {split: features(data, data["known_hits"] if name == "full_history"
                                           else data["known_hits"][..., :0]) for split, data in splits.items()}
            fixed = {split: {**data, "features": encoded[split]} for split, data in splits.items()}
            readout, readout_selection = fit_readout(readout_start, fixed["train"], readout_batch, fixed.get("validation"))
            start = twins
            if compare_warm:
                mc_train = {**fixed["train"], "mc_return": mc_return}
                start, _ = fit_mc(twins, mc_train, jax.random.fold_in(critic_batch, 0))
            critics, _ = fit_critics(repeat_probes(start), fixed["train"], critic_batch)
            record = {split: jax.tree.map(lambda x: np.asarray(x).tolist(),
                                           score(readout, critics, data, reference_values.get(split)))
                      for split, data in fixed.items()}
            if compare_warm and name == "full_history":
                values = all_values(start, fixed["validation"]).mean(axis=1)
                check = exact_q_scores(values, fixed["validation"], reference_values["validation"])
                record["mc_validation_exact_q_rmse_legal_twin_mean"] = float(check["exact_q_rmse_legal"][0])
            if readout_selection is not None:
                record["readout_selection"] = readout_selection
            if name == "next_hit_gru" and memory_selection is not None:
                record["memory_selection"] = memory_selection
                for split, data in splits.items():
                    record[split]["joint_next_hit_brier"] = float(next_hit_brier(joint, data))
            results.append({"seed": seed, "memory": name, **record})
            print(f"{seed} {name}: held-out Brier {record['heldout']['next_hit_brier']:.5f}", flush=True)
    return results


def layout_counts(episodes):
    # Complete episodes reveal every ship cell through observed hits.
    layouts = {
        split: set(np.sum((1 << np.maximum(0, np.asarray(data.actions))) * np.asarray(data.next_hit, dtype=int), axis=0))
        for split, data in episodes.items()
    }
    return {
        "distinct": {split: len(boards) for split, boards in layouts.items()},
        "shared": {f"{a}/{b}": len(layouts[a] & layouts[b]) for a, b in combinations(layouts, 2)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=256)
    parser.add_argument("--validation-episodes", type=int, default=0, help="Independent checkpoint-selection episodes")
    parser.add_argument("--heldout-episodes", type=int, default=256)
    parser.add_argument("--prediction-updates", type=int, default=1000)
    parser.add_argument("--critic-updates", type=int, default=1000)
    parser.add_argument("--critic-fit", choices=("scalar", "flashsac"), default="scalar",
                        help="Scalar Huber (default) or FlashSAC-inspired categorical residual critics")
    parser.add_argument("--mc-warm-start-updates", type=int, metavar="STEPS",
                        help="Fit MC for STEPS before Retrace (defaults to the full-history min/mean audit)")
    parser.add_argument("--warm-memory-comparison", action="store_true",
                        help="Compare full history and both GRUs using MC warm starts and twin-mean backups")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=91731)
    parser.add_argument("--prior-json", type=Path, help="Paper placement-law export for exact value scoring")
    parser.add_argument("--disjoint-layouts", action="store_true", help="Draw from disjoint layout groups from --prior-json")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/battleship-fixed-replay"))
    args = parser.parse_args(argv)
    if min(args.train_episodes, args.heldout_episodes, args.prediction_updates, args.critic_updates,
           args.batch_size, args.width, args.num_seeds) < 1 or min(args.seed, args.data_seed) < 0:
        parser.error("counts and width must be positive, seeds nonnegative")
    if args.validation_episodes < 0:
        parser.error("--validation-episodes must be nonnegative")
    if args.disjoint_layouts and not (args.prior_json and args.validation_episodes):
        parser.error("--disjoint-layouts requires --prior-json and a validation split")
    if args.warm_memory_comparison and args.mc_warm_start_updates is None:
        parser.error("--warm-memory-comparison requires --mc-warm-start-updates")
    if args.mc_warm_start_updates is not None:
        if args.mc_warm_start_updates < 1:
            parser.error("--mc-warm-start-updates must be positive")
        if not (args.critic_fit == "flashsac" and args.prior_json and args.validation_episodes) or args.disjoint_layouts:
            parser.error("warm-start runs need flashsac, --prior-json, validation, and the original placement law")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")

    started = time.perf_counter()
    env = Battleship()
    prior = load_prior(args.prior_json, env) if args.prior_json else None
    groups = layout_groups(prior, args.data_seed + 6) if args.disjoint_layouts else None
    episodes = {}
    for offset, split in enumerate(("train", "heldout", "validation")):
        count = getattr(args, f"{split}_episodes")
        if count:
            seed = args.data_seed + 2 * offset
            boards = draw_boards(prior, groups[split], count, seed, (env.rows, env.cols)) if groups is not None else None
            episodes[split] = collect_replay(env, count, seed, seed + 1, boards=boards)
    splits = {name: prepare(data) for name, data in episodes.items()}
    reference_values = {}
    if prior is not None and groups is None:
        for name, data in splits.items():
            legal = np.asarray(episodes[name].observations[..., 1:], dtype=bool)
            reference_values[name] = jnp.asarray(exact_values(
                prior, np.asarray(data["known_hits"]), legal, np.asarray(data["valid"]), sum(env.ship_lengths), GAMMA,
            ))
        print("Exact uniform-legal action values computed for all splits.", flush=True)
    layouts = layout_counts(episodes)
    if groups is not None and any(layouts["shared"].values()):
        raise AssertionError("Disjoint layout split contains a repeated layout across splits")
    result = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "board": [env.rows, env.cols],
        "ship_lengths": env.ship_lengths, "gamma": GAMMA, "target_tau": TAU, "learning_rate": LR,
        "probe_order": PROBES, "lags": LAGS, "critic_reward_scale": 1 / env.num_actions,
        "split_support": {name: support_metrics(data) for name, data in splits.items()},
        "observed_layouts": layouts,
    }
    if args.prior_json:
        result["prior_sha256"] = hashlib.sha256(args.prior_json.read_bytes()).hexdigest()
    if groups is not None:
        result["layout_split"] = {split: {"available": len(ids), "prior_mass": float(prior[1][ids].sum())}
                                  for split, ids in groups.items()}
    if reference_values:
        result["exact_full_history_trace_stats"] = {name: oracle_trace_stats(ref, splits[name])
                                                      for name, ref in reference_values.items()}
    if args.mc_warm_start_updates is not None and not args.warm_memory_comparison:
        result["mc_warm_start_max_validation_rmse_reward_units"] = MC_WARM_START_MAX_RMSE
    result["results"] = run_experiment(args, splits, reference_values)
    result["runtime"] = {"backend": jax.default_backend(), "matmul_precision": jax.config.jax_default_matmul_precision,
                         "elapsed_seconds": time.perf_counter() - started}
    if args.critic_fit == "flashsac":
        result["critic_architecture"] = {"atoms": ATOMS, "support_scaled": SUPPORT, "residual_blocks": 2, "expansion": 4}
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(args.output_dir / "episodes.npz", **{
        f"{split}_{key}": value for split, data in episodes.items() for key, value in data._asdict().items()
    })
    (args.output_dir / "summary.json").write_text(payload + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
