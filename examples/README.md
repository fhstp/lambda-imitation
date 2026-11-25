# Online memory-learning experiments

Run from the repository root after `pip install -e ".[experiments]"`.
The two entry points share the same training, evaluation, checkpoint and
optional probe implementation. `--help` lists the complete supported interface;
unknown flags and unknown sweep parameters are errors.

## Methods

- `--method ac`: entropy-regularised actor plus task critic.
- `--method critics`: add both auxiliary Retrace critics, with discrepancy
  coefficient zero.
- `--method ld`: add both critics and the squared discrepancy objective.

Auxiliary regression uses **Huber loss with threshold 1**. The task critic and
discrepancy use squared error. Uniform replay, reward-only critic backups,
zero-start burn-in, and stopped actor gradients into recurrent memory are fixed
parts of the protocol. The identity-memory control retains actor gradients into
its feed-forward embedding.

## Battleship: paper configurations

The default task is 5×5 with ships of lengths three and two. Only the latest
shot's hit/miss bit and previous action reach the network. A separate action
mask prevents firing twice at the same cell. Clearing the board in N shots
gives return `26 - N`.

These commands reproduce the three selected off-policy **configurations**.
Each runs ten seeds with the recorded base seed plus 0 through 9:

```bash
# Recurrent AC + Retrace discrepancy
python examples/battleship.py --method ld --num-seeds 10 --seed 7451238 \
  --rounds 50 --train-steps 10000 --memory-hidden-dim 512 \
  --fe-lr 1e-5 --actor-lr 1e-4 --critic-lr 1e-4 \
  --batch-size 128 --burn-in-length 10 --sequence-length 40 \
  --lambda-truncation 50 --lambda1 0.05 --lambda2 0.85 --lambda-coef 0.01 \
  --eval-episodes 50 --output-dir outputs/battleship-ld

# Recurrent AC baseline
python examples/battleship.py --method ac --num-seeds 10 --seed 842482347 \
  --rounds 50 --train-steps 10000 --memory-hidden-dim 512 \
  --fe-lr 1e-5 --batch-size 128 --burn-in-length 15 --sequence-length 28 \
  --eval-episodes 50 --output-dir outputs/battleship-ac

# Memoryless AC control
python examples/battleship.py --method ac --memory-type identity \
  --num-seeds 10 --seed 42 --rounds 50 --train-steps 10000 \
  --fe-lr 1e-4 --burn-in-length 10 --sequence-length 50 \
  --eval-episodes 50 --output-dir outputs/battleship-memoryless
```

All use γ=0.99, α=0.1, τ=0.005, replay capacity 100,000 and the
Allen et al. Battleship skip-connection embedding. Recurrent agents use a
512-unit GRU and one-hidden-layer heads of width 512, with critic LayerNorm.
The memoryless control substitutes a third embedding layer for the GRU.

| Configuration | Burn-in / learning / tail | Random prefill per seed |
|---|---|---:|
| Recurrent AC | 15 / 28 / 50 | 11,904 |
| Recurrent AC + discrepancy | 10 / 40 / 50 | 12,800 |
| Memoryless AC | 10 / 50 / 50 | 14,080 |

The paper analyses checkpoints through **500,000 total interactions**, including
prefill. Filter on `env_interactions <= 500000`; fifty 10,000-step rounds also
produce checkpoints beyond that analysis window. Original runs used a longer
training budget. Their result snapshots and PPO comparison/figure scripts are
in the companion paper repository. PPO is the Allen et al. reference
implementation, not a method implemented by this learner.

The shared runner preserves the learner's loss, architecture and replay
conventions, but reorganises RNG streams and checkpoint storage. It is not a
bitwise replay of legacy run trajectories. Historical checkpoint pickles are
not compatible with the publication schema.

`reference/reference/*` evaluates the Bayes-density heuristic using its own
shot history; `reference/random/*` evaluates a uniformly random legal policy.
The reference is evaluation-only. The paper's exact reference expectation is
computed by the paper repository's enumeration script; the runner reports a
sampled reference evaluation.

## Battleship: fixed-replay diagnostic

See the [server handoff](BATTLESHIP_SERVER_HANDOFF.md) for pilot results,
the next calibration check, and a one-replay-per-GPU command.

This follow-up keeps the 5×5 board, both policies uniform over legal shots,
and complete, independent training and held-out episodes fixed. It does
not change the online runner, train an actor, or use a gap to update memory.

```bash
# CPU smoke test, not a meaningful comparison
JAX_PLATFORMS=cpu python examples/battleship_fixed_replay.py \
  --train-episodes 8 --heldout-episodes 8 --prediction-updates 2 \
  --critic-updates 2 --batch-size 2 --width 8 \
  --output-dir outputs/battleship-fixed-smoke
```

The only memory-training label is the **next shot's hit bit**, read
before auto-reset, including the terminal shot. There is no hidden-board
input or supervision. Fit fresh diagnostic readouts and critic pairs to
four frozen representations: no memory, the full visible shot record
(a learned readout, not an exact Bayes oracle), the initial GRU, and the
same GRU trained on next-hit prediction. All heads see the same current
hit bit, previous action, and legal mask. Heads and replay minibatches
start identically across representations for each model seed. The replay
is shared across seeds (`--data-seed` is separate from `--seed`).

By default, probe heads use the package's twin-min bootstrap, Huber regression to
detached targets, and EMA with rewards divided by 25. Fit a shared λ=0 reference
and three λ=.85 probes: ordinary, trace-after-previous-hit, and
trace-after-previous-miss. Gates depend only on the previous shot's
outcome and cut future residuals, not the current one. The two qualified
heads are also contrasted directly; this is a proposed diagnostic, not
an identification guarantee.

`episodes.npz` stores time-major public replay including valid-step
masks and behavior propensities. `summary.json` reports separate train
and held-out next-hit and older-shot Brier/NLL, squared gaps in raw
reward units, per-sample Retrace target RMS error (not a population
fixed-point residual), and retained one-step TD magnitude and variation
by probe. Counts are by depth and action, with passes, hits and
terminal transitions excluding episode starts. Mean forward trace mass includes the
current step. A small gap with poor support or low retained TD signal
is inconclusive. The reported behavior return describes the fixed
replay, not a learned policy. Use a fresh output directory for each run.

To add validation-based checkpoint selection without tuning on the held-out
episodes:

```bash
JAX_PLATFORMS=cpu python examples/battleship_fixed_replay.py \
  --train-episodes 2048 --validation-episodes 512 --heldout-episodes 512 \
  --data-seed 91741 --num-seeds 3 --output-dir outputs/battleship-fixed-validation
```

For the joint next-hit predictor and each fresh diagnostic readout, choose the
lowest validation next-hit Brier among the initial state and up to four
evenly spaced checks. All optimizer updates use training episodes only;
the critics keep their fixed update budget and are not selected by their gaps.
The report records the curves, chosen updates, and the joint predictor's
Brier separately from the frozen-memory readout's. The three splits use
independent episodes drawn from the same placement law, not disjoint board
layouts. The report counts distinct and shared layouts from completed visible
shot records.

For an exact critic control, add `--prior-json PATH` to the same command and
use a new output directory. `PATH` is the paper's `figures/data/battleship_bayes.json`;
the runner uses the placement probabilities, not the heuristic policy returns.
The exact action values use the posterior given past hits/misses and the uniform
distribution over the remaining shot order, at the critic's discount. These
values are evaluation-only. The report adds each probe's RMSE and signed bias
against that reference and the sampled trace-target error at the exact fixed
point. At full visible history, all population probes share that fixed point;
any fitted gap there is calibration error, not a memory discrepancy.

For the FlashSAC-inspired comparison, add `--critic-fit flashsac` to the
exact-control run, again using a fresh output directory. This ports the RMS
residual blocks, unit-L2 output features, and 51-atom categorical loss from
`origin/feat/battleship-b200-sweep` (`2e9857b`). Each twin fits a two-hot
projection of the same scalar Retrace backup onto `[-1.5, 1.5]` in scaled
reward units. The backup and gap still use the minimum of the two categorical
means. The report includes the fraction of scored targets outside the support
before projection. This changes only the diagnostic critics, not the replay,
memory training, prediction checkpoint selection, or online learner.

To isolate the bootstrap, add `--mc-warm-start-updates 4000` to the FlashSAC
exact-control command with a validation split (and a fresh output directory).
This runs only full-history critics. The two twins fit completed-episode
discounted returns without bootstrapping. If the final twin mean is within
4 raw reward units RMSE on validation, each Retrace probe starts from that
same fitted pair. Min and mean backups share initialization, minibatches,
EMA and the fixed `--critic-updates` budget. Both arms report both readouts
so the backup effect isn't confounded with how twins are scored. Validation
curves and held-out endpoint scores include per-shot signed bias; ignore
depths with zero support in the shot counts. Exact values are never training
targets, and the validation check does not select a checkpoint.

To test the resulting gap as a memory diagnostic, add
`--warm-memory-comparison`. This fits the critics separately on full history,
the untrained GRU and the next-hit GRU. All three use the same fixed Monte
Carlo and twin-mean Retrace budgets and paired minibatches. Gap scoring still
uses the twin minimum for comparability with the earlier runs. The
full-history warm-start error is reported, not used to select or skip fits.
Only prediction checkpoints are selected, using validation Brier.

```bash
prior=/path/to/lambda_paper/figures/data/battleship_bayes.json
for replay in 91841 91941 92041; do
  JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python examples/battleship_fixed_replay.py \
    --train-episodes 2048 --validation-episodes 512 --heldout-episodes 512 \
    --data-seed "$replay" --seed 42 --num-seeds 3 --prior-json "$prior" \
    --critic-fit flashsac --mc-warm-start-updates 4000 --warm-memory-comparison \
    --prediction-updates 1000 --critic-updates 1000 \
    --output-dir "outputs/battleship-warm-memory-$replay"
done
```

Compare held-out next-hit Brier and the squared ungated gap (λ=.85 versus
λ=0) within each replay and model seed. Use each replay's full-history gap
as a calibration control, not a correction to subtract. The three model
seeds within a run share the same replay.

Add `--disjoint-layouts` with `--prior-json` and a validation split for an
unseen-layout prediction test. Unique layouts are shuffled and split 70/15/15
before collecting replay; within each split, boards are drawn with their
renormalized placement probabilities. Validation still only selects prediction
checkpoints. No board layout reaches two splits, and no board tensor reaches
the learner. Exact critic calibration is reported on the original placement
law, not on these shifted splits.

## Minesweeper

```bash
python examples/minesweeper.py --method ld --num-seeds 5 \
  --output-dir outputs/minesweeper-ld
python examples/minesweeper.py --method ac --num-seeds 5 \
  --output-dir outputs/minesweeper-ac
python examples/minesweeper.py --method critics --num-seeds 5 \
  --output-dir outputs/minesweeper-critics
```

The task is a partial 6×6 board with six mines. Actions reveal one square; there
is no flood fill, action masking or protected first move. Observations contain
only the latest clue, so previous-action input identifies its location.

Defaults: GRU/embedding/heads of width 128, batch 32, full-episode burn-in 30,
learning length 32, tail 32, α=0.01, λ=(0,0.95), discrepancy coefficient 0.01,
40 rounds × 5,000 interactions, and 3,008 random prefill transitions per seed.
The history-only reference selects unqueried neighbours of previously observed
zero clues, falling back to unqueried cells. It never consults unseen mines.
`known_safe_choice` and `repeat_fraction` report history-based decision
diagnostics. An evaluation with no known-safe opportunities records JSON null.

Minesweeper is an additional experiment, not yet a paper result.

### Matched sweeps

```bash
wandb sweep examples/sweeps/minesweeper_baseline.yaml
wandb sweep examples/sweeps/minesweeper_ld.yaml
EXPERIMENT_OUTPUT_DIR=/path/to/results wandb agent <entity/project/sweep-id>
```

Both searches use five fixed seeds, 200,000 post-prefill interactions per seed,
the same shared search spaces and 40-trial caps. The objective is
`final/return_smoothed/mean`: average each seed's final five greedy evaluations,
then average seeds. The discrepancy search additionally tunes its coefficient.
Every sweep run gets a separate `run_<id>` output subdirectory.

## Evaluation, logging and budgets

`--num-seeds` runs seeds concurrently using `jax.vmap`; choose a count that fits
your device memory. Replay and optimizer states are separate per seed.

Each evaluation records both **greedy and sampled** policy returns. Metrics
include each seed plus their mean and sample standard deviation. Training,
evaluation and optional probes use separate RNG streams. Training time is
device-synchronised; the first round's timing explicitly includes compilation.

- `train_env_steps`: online interactions after prefill, per seed.
- `env_interactions`: `prefill_steps + train_env_steps`, per seed.
- Evaluation, reference and probe rollouts are excluded from the training budget.
- By default, prefill size is `batch_size × (burn-in + learning + tail)`.
  `--prefill-steps` can override it and must fit the buffer.

All environments reset memory and previous-action input at episode boundaries.
For the recorded Battleship protocol, rollout history additionally
starts at zero at each training round; the environment state continues.
Minesweeper retains rollout history across rounds, matching its original
pilot protocol. These choices are fixed by the environment specification and
recorded in `config.json`.

Outputs:

```text
config.json                 resolved environment/training configuration
metrics.jsonl               per-round metrics and reference/probe evaluations
summary.json                final-window greedy-return summary
checkpoint_<round>.pkl      optional periodic resumable checkpoints
checkpoint_final.pkl        final resumable checkpoint
probe_<round>/              optional per-seed datasets/predictions and figures
```

Add `--wandb` to log the same metrics; `--wandb-project` and
`--wandb-run-name` select their destination. Local outputs are always written.
The final summary averages available final evaluations if fewer than
`--final-return-window` were recorded; it does not interpolate missing points.

## Checkpoint continuation

```bash
python examples/battleship.py --rounds 100 \
  --resume-from outputs/battleship-ld/checkpoint_final.pkl \
  --output-dir outputs/battleship-continued \
  --method ld --num-seeds 10 --seed 7451238
```

Supply the same training settings as the saved run, including any nondefault
ones. `--rounds` is the total target budget. Checkpoints contain networks,
targets, optimizer states, replay, training RNG, environment state, memory,
previous actions and metric history. Incompatible training configurations are
rejected; evaluation/probe cadence, logging, output location and total rounds
may change. Resuming restores metric history from the checkpoint.

## Optional memory decoding

Add `--probe` for final decoding and `--probe-every N` for periodic decoding.
Configure its budget with `--probe-collect-steps`, `--probe-steps`,
`--probe-hidden-dim`, `--probe-batch-size`, and `--probe-lr`.

Probes fit a two-hidden-layer MLP on independent sampled-policy training and
test rollouts. They never train the agent or provide privileged input to it.

- **Battleship:** binary ship occupancy. Observed-cell scores measure retention;
  unobserved-cell scores measure inference.
- **Minesweeper:** categorical neighbour counts. Observed-cell scores measure
  clue retention; unobserved-cell scores measure clue inference. This is not a
  mine-location oracle for the policy.

Outputs include balanced accuracy, per-class recalls, errors per state, exact
map accuracy and cross-entropy in bits; binary probes also report tie-corrected
AUROC. Missing-class statistics are null. Recency buckets use time since first
observation. Figures outline observed cells rather than replacing
predictions with known truth. Probe scores should be interpreted alongside
class balance and untrained-memory controls, not raw accuracy alone.
