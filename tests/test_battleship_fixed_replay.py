"""Observable labels, correct history shift, and end-to-end fixed replay."""

import json
from itertools import permutations
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lambda_imitation.envs.battleship import Battleship

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples"), *sys.path]):
    import battleship_fixed_replay as fixed
    from _flash_critics import SUPPORT, categorical_mean, two_hot


def test_replay_uses_legal_shots_and_keeps_the_terminal_hit():
    replay = fixed.collect_replay(Battleship(), 8, 43, 44)
    obs, actions, rewards, done, hit, valid, mu = map(np.asarray, replay)
    assert np.all(done.sum(axis=0) == 1)
    assert np.all(hit[done] == 1)
    assert np.all(hit.sum(axis=0) == 5)
    np.testing.assert_array_equal(rewards.sum(axis=0), 26 - valid.sum(axis=0))
    np.testing.assert_array_equal(valid[1:], valid[:-1] & ~done[:-1])
    np.testing.assert_array_equal(obs[..., 0][1:][valid[1:]], hit[:-1][valid[1:]])
    assert np.all(obs[..., 1:][valid][np.arange(valid.sum()), actions[valid]])
    np.testing.assert_allclose(mu[valid], 1 / obs[..., 1:].sum(-1)[valid], atol=1e-8)
    assert np.all(actions[~valid] == -1)

    data = fixed.prepare(replay)
    assert not np.asarray(data["previous"][0]).any()
    assert not np.asarray(data["previous"][~valid]).any()
    np.testing.assert_allclose(data["ratios"][valid], 1, atol=1e-7)
    np.testing.assert_array_equal(fixed.gates(data)[2], obs[..., 0])
    # A changed shot label may change a later history, never the current input.
    changed = fixed.prepare(replay._replace(next_hit=replay.next_hit.at[0, 0].set(1 - hit[0, 0])))
    np.testing.assert_array_equal(changed["public"], data["public"])
    np.testing.assert_array_equal(fixed.gates(changed), fixed.gates(data))
    np.testing.assert_array_equal(changed["known_hits"][0], data["known_hits"][0])
    assert not np.array_equal(changed["known_hits"][1, 0], data["known_hits"][1, 0])


def test_two_hot_targets_preserve_clipped_mean():
    values = jnp.array([-2.0, -1.5, -0.507, 0.123, 1.5, 2.0])
    projected = two_hot(values)
    np.testing.assert_allclose(projected.sum(-1), 1)
    assert np.all((projected > 0).sum(-1) <= 2)
    np.testing.assert_allclose(categorical_mean(jnp.log(projected)), jnp.clip(values, *SUPPORT), atol=2e-7)


def test_monte_carlo_returns_stop_at_each_terminal():
    data = {
        "rewards": jnp.array([[-1., -1.], [4., -1.], [0., 4.], [0., 0.]]),
        "dones": jnp.array([[False, False], [True, False], [True, True], [True, True]]),
        "taken": jnp.zeros((4, 2, 4)),
    }
    gamma = fixed.GAMMA
    expected = [[4 * gamma - 1, 4 * gamma**2 - gamma - 1], [4, 4 * gamma - 1], [0, 4], [0, 0]]
    np.testing.assert_allclose(4 * fixed.monte_carlo_returns(data), expected, atol=1e-6)


@pytest.mark.parametrize("critic_fit", ("scalar", "flashsac"))
def test_fixed_replay_smoke(tmp_path, critic_fit):
    out = tmp_path / "run"
    result = fixed.main([
        "--train-episodes", "4", "--validation-episodes", "2", "--heldout-episodes", "3", "--prediction-updates", "2",
        "--critic-updates", "2", "--width", "8", "--batch-size", "2", "--critic-fit", critic_fit,
        "--output-dir", str(out),
    ])
    assert [r["memory"] for r in result["results"]] == ["memoryless", "full_history", "untrained_gru", "next_hit_gru"]
    for row in result["results"]:
        for split in ("train", "validation", "heldout"):
            assert 0 < row[split]["next_hit_brier"] < 1
            assert 0 < row[split]["older_shots_brier"] < 1
            assert set(row[split]["squared_gaps_reward_units"]) == set(fixed.GAPS)
            assert np.all(np.isfinite(row[split]["retrace_target_rms_reward_units"]))
            assert len(row[split]["gated_td_std_reward_units"]) == len(fixed.PROBES)
            clipping = row[split].get("categorical_target_clipped_fraction")
            if critic_fit == "flashsac":
                assert len(clipping) == len(fixed.PROBES)
                assert all(0 <= p <= 1 for p in clipping)
            else:
                assert clipping is None
        select = row["readout_selection"]
        assert select["selected_update"] == min(select["curve"], key=lambda p: p["validation_brier"])["update"]
    trained = result["results"][3]
    selection = trained["memory_selection"]
    assert trained["validation"]["joint_next_hit_brier"] == min(p["validation_brier"] for p in selection["curve"])
    with np.load(out / "episodes.npz") as saved:
        assert set(saved.files) == {f"{s}_{key}" for s in ("train", "validation", "heldout") for key in fixed.Episodes._fields}
        assert saved["train_valid"].shape == (25, 4)
        assert saved["validation_valid"].shape == (25, 2)
        assert saved["heldout_valid"].shape == (25, 3)
        passes = np.asarray(result["split_support"]["heldout"]["gate_passes_by_probe_depth_action"])
        assert not passes[0].any() and not passes[:, 0].any()
        np.testing.assert_array_equal(passes[2] + passes[3], passes[1])
    assert (out / "summary.json").is_file()


def test_validation_can_keep_an_earlier_checkpoint():
    def error(params, data):
        return ((params - data["target"])**2).mean()

    fit = fixed.make_fit(lambda params, _, data: error(params, data), 8, 2, validation_score=error)
    train = {"valid": jnp.ones((1, 2), bool), "target": jnp.ones((1, 2))}
    validation = {**train, "target": jnp.zeros((1, 2))}
    start, key = jnp.float32(0), jax.random.key(0)
    selected, report = fit(start, train, key, validation)
    final, _ = fit(start, train, key)
    updates = []
    observed, selection = fit(start, train, key, observe=lambda step, _: updates.append(step))
    assert report["selected_update"] == 0 and selected == start < final
    assert report["curve"][0]["train_brier"] > report["curve"][-1]["train_brier"]
    np.testing.assert_allclose(report["curve"][-1]["train_brier"], error(final, train), atol=1e-7)
    assert selection is None and updates == [0, 2, 4, 6, 8]
    np.testing.assert_allclose(observed, final, atol=1e-7)


def tiny_prior(tmp_path):
    env = Battleship(2, 2, (2,))
    data = {"rows": 2, "cols": 2, "ship_lengths": [2], "outcomes": [
        {"board_bits": board, "probability": weight}
        for board, weight in ((3, 0.05), (3, 0.15), (5, 0.4), (10, 0.1), (12, 0.3))
    ]}
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(data))
    return env, fixed.load_prior(path, env)


def test_bootstrap_audit_and_memory_comparison_share_warm_mean_fit(tmp_path):
    env, _ = tiny_prior(tmp_path)
    args = [
        "--train-episodes", "4", "--validation-episodes", "2", "--heldout-episodes", "3",
        "--critic-fit", "flashsac", "--mc-warm-start-updates", "2", "--prediction-updates", "2",
        "--critic-updates", "2", "--width", "8", "--batch-size", "2", "--prior-json", str(tmp_path / "prior.json"),
    ]
    with patch.object(fixed, "Battleship", return_value=env):
        rows = fixed.main([*args, "--output-dir", str(tmp_path / "audit")])["results"]
        compared = fixed.main([*args, "--warm-memory-comparison", "--output-dir", str(tmp_path / "comparison")])["results"]
    assert [row["memory"] for row in rows] == ["full_history"]
    mc = rows[0]["monte_carlo"]["curve"][-1]["validation"]
    low, mean = (rows[0]["warm_retrace"][name] for name in ("min", "mean"))
    start = low["curve"][0]["validation"]
    assert start == mean["curve"][0]["validation"]
    for readout in ("mean", "min"):
        np.testing.assert_allclose(start[readout]["exact_q_rmse_legal"],
                                   mc[readout]["exact_q_rmse_legal"] * len(fixed.PROBES), atol=1e-6)
        assert not any(start[readout]["squared_gaps_reward_units"].values())
    assert low["heldout"]["mean"]["exact_q_bias_legal"] != mean["heldout"]["mean"]["exact_q_bias_legal"]
    assert [r["memory"] for r in compared] == ["full_history", "untrained_gru", "next_hit_gru"]
    np.testing.assert_allclose(compared[0]["mc_validation_exact_q_rmse_legal_twin_mean"],
                               mc["mean"]["exact_q_rmse_legal"][0], atol=1e-6)
    control = compared[0]["heldout"]
    np.testing.assert_allclose(control["exact_q_rmse_legal"], mean["heldout"]["min"]["exact_q_rmse_legal"], atol=1e-6)
    np.testing.assert_allclose(list(control["squared_gaps_reward_units"].values()),
                               list(mean["heldout"]["min"]["squared_gaps_reward_units"].values()), atol=1e-6)
    assert all(0 < r["heldout"]["next_hit_brier"] < 1 for r in compared)


def test_exact_values_match_enumerated_boards_and_legal_orders(tmp_path):
    _, prior = tiny_prior(tmp_path)
    hits = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    legal = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]], dtype=bool)
    valid = np.array([True, True, False])
    gamma = 0.9
    result = fixed.exact_values(prior, hits, legal, valid, 2, gamma)
    expected = np.zeros_like(result)
    for i in (0, 1):
        for action in np.flatnonzero(legal[i]):
            total = mass = 0
            for bits, weight in zip(*prior):
                board = (bits & (1 << np.arange(4))) != 0
                if not np.array_equal(board[~legal[i]], hits[i, ~legal[i]]):
                    continue
                mass += weight
                returns = []
                for order in permutations(x for x in np.flatnonzero(legal[i]) if x != action):
                    last = max(t for t, a in enumerate((action, *order)) if board[a])
                    returns.append(-sum(gamma**t for t in range(last)) + 4 * gamma**last)
                total += weight * np.mean(returns)
            expected[i, action] = total / mass
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_disjoint_layout_groups_survive_rollout(tmp_path):
    env, prior = tiny_prior(tmp_path)
    groups = fixed.layout_groups(prior, 19)
    episodes = {}
    for name, idx in groups.items():
        boards = fixed.draw_boards(prior, idx, 8, 22, (2, 2))
        replay = fixed.collect_replay(env, 8, 22, 23, boards=boards)
        bits = 1 << np.maximum(0, np.asarray(replay.actions))
        np.testing.assert_array_equal((bits * replay.next_hit).sum(axis=0),
                                      boards.reshape(8, -1) @ (1 << np.arange(4)))
        episodes[name] = replay
    assert not any(fixed.layout_counts(episodes)["shared"].values())
