# Battleship fixed-replay server handoff

**Goal:** find out whether the fitted Retrace gap can distinguish useful memory,
not whether a policy can get a higher return. This branch (`battleship-fixed-replay`,
based on `07381e7`) adds a [fixed-replay runner](battleship_fixed_replay.py) and
tests. The online Battleship learner is unchanged. Use next-hit prediction to
train and select memory; do not use the gap for either.

## What we know

- **Parity:** a small gap could hide bad memory when the gate removed residual
  variation, and even well-fitted frozen heads could give harmful updates.
  Averaging the final write for prediction recovered 18/18 successful starts
  versus 12/18 with hard-sampled readout fits.
- **Battleship:** 5×5, ships (3,2), both policies uniform over legal shots.
  The frozen readout's held-out next-hit Brier improved from 0.1705 to 0.1507
  with GRU training. On 133 held-out layouts absent from both train and
  validation, it improved from 0.1705 to 0.1520. These are prediction results,
  not policy returns. The hit label is taken before auto-reset, including on
  terminal shots; neither the current shot outcome nor the hidden board is input.
- **Calibration:** with full visible history all exact population heads have
  the same Q. The fitted squared ungated gap on replay 91741 went
  **432.84 → 64.51 → 0.98** (scalar → FlashSAC-inspired → Monte Carlo warm
  start with twin-mean bootstrap). Scored gaps use the twin minimum in all
  three. At the warm start, twin-mean exact-Q RMSE was 1.79 reward units; after
  1,000 λ=0 updates it was 1.79 with mean vs 2.42 with min backups, holding
  the readout fixed to the mean. This is not a hard gap floor: the validation
  gap was still growing over the 1,000 updates.

The locked recipe was then tested on **three fresh replays** (91841, 91941,
92041) × model seeds 42–44, with 2,048/512/512 train/validation/holdout episodes
per replay. All numbers below are held-out means:

| Metric | Full history | Untrained GRU | Next-hit GRU |
|---|---:|---:|---:|
| Next-hit Brier | 0.1372 | 0.1709 | 0.1497 |
| Older-shot Brier | 0.0023 | 0.1511 | 0.0764 |
| Squared ungated gap (raw reward²) | 1.126 | 1.222 | 1.221 |

Both prediction metrics improved in **9/9** paired fits. The ungated gap fell
in 9/9 on training replay but only **4/9** on holdout. We also tested λ=.85
traces that continue only after a **previous hit** or a **previous miss**.
The hit and miss gaps versus λ=0 fell in **1/9** and **4/9** held-out pairs;
the direct hit-vs-miss contrast fell in **4/9**. A gate affects later trace
residuals, not the current TD residual. None reliably ranked memory here.

## Next scientific check — not implemented

Separate **head fitting error** from **a weak gap signal** before another
architecture sweep. On a small board, choose two explicit tabular memories
that differ in exact next-hit prediction while sharing the current observation
and legal mask. Enumerate boards and legal shot paths under the same policy.
For each memory and gate, condition the Retrace backup on its
representation–action row and solve backward in shot depth (the legal mask
fixes depth). Verify that the full-history heads agree. Compare those exact
*compressed-state* fixed points and gaps with fits on the same representations.
If needed, solve the same equations on supported rows of a finite replay to
separate replay error from neural fit error. Error against full-history Q on
a GRU is **not** a pure fit error; the GRU can intentionally alias histories.

If exact gaps separate the controls but fitted gaps don't, work on the heads.
If even the exact gaps don't separate them, improve the gate or objective
before spending GPUs on fitting. Retain the current gate support, trace mass,
and within-gate TD variation checks: a small gap without signal is inconclusive.

## Transfer and verify

- Move the committed branch. If it isn't on a remote, run
  `git bundle create battleship-fixed-replay.bundle battleship-fixed-replay`
  and copy it to the server, then
  `git clone -b battleship-fixed-replay battleship-fixed-replay.bundle lambda-imitation`.
  The bundle does not include ignored `outputs/` or the paper checkout.
- For `--prior-json`, copy `figures/data/battleship_bayes.json` from the
  `lambda_paper` checkout (verified at `15bda9cef74026419d5af1ca2e12ef56cad5397f`).
  Its SHA-256 is `e7081144979bce2369695ef0ad448f7531016521618f03b601f2ec4f8c622cf9`.
  The runner uses its placement probabilities, not heuristic policy returns.
  Exact Q is evaluation-only. Keep the original placement law for this
  comparison; `--disjoint-layouts` is a separate prediction test.
- If transferring old results, copy `outputs/battleship-bootstrap-audit/`
  and `outputs/battleship-warm-memory-{91841,91941,92041}/` separately.
  Each has `summary.json` and `episodes.npz`; none is needed to generate
  new replay. No external tracker or service is needed.

From the transferred repo root, on a host with a compatible NVIDIA driver
and Python 3.12, the baseline package versions can be installed in a fresh
environment with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gymnax,dev]' 'jax[cuda12]==0.7.1' \
  'flax==0.11.1' 'optax==0.2.5' 'numpy==2.3.1' 'chex==0.1.90' 'gymnax==0.0.9'
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_battleship_fixed_replay.py tests/test_retrace.py
```

The local full CPU suite passed **209 tests**. On the server, check CUDA with
`JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())'` in a one-GPU
allocation. Run replay 91841 once with the command below and compare its
three-seed mean Brier (untrained **0.17166**, trained **0.15058**) and
full-history squared ungated gap (**1.139**) with the pilot. Expect small
numerical differences across devices, not bitwise equivalence. Record
`git rev-parse HEAD`, `python -m pip freeze`, `nvidia-smi`, and the prior hash.

## Parallel GPUs and statistical plan

Run **one process per replay on one visible GPU**. Let the job scheduler set
`CUDA_VISIBLE_DEVICES`, or set it to a different allocated GPU for each worker
on one host. Give each worker a distinct `REPLAY_SEED` and the same `OUT`
study root. For fresh array jobs use `REPLAY_SEED=$((93041 + 100 * task_index))`,
starting at task 0: the runner also consumes `data_seed + 1` through `+5`
for the split streams. Don't count the replay-91841 verification in the
confirmatory sample.

```bash
# Set PRIOR to the transferred JSON, OUT to a new study root, and REPLAY_SEED per job.
: "${PRIOR:?set the prior path}" "${OUT:?set the study root}" "${REPLAY_SEED:?set the replay seed}"
printf '%s  %s\n' e7081144979bce2369695ef0ad448f7531016521618f03b601f2ec4f8c622cf9 "$PRIOR" |
  sha256sum -c - || exit 1
mkdir -p "$OUT/logs"
(
  set -o noclobber
  JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -u examples/battleship_fixed_replay.py \
    --train-episodes 2048 --validation-episodes 512 --heldout-episodes 512 \
    --data-seed "$REPLAY_SEED" --seed 42 --num-seeds 3 --prior-json "$PRIOR" \
    --width 64 --batch-size 32 --prediction-updates 1000 \
    --critic-fit flashsac --mc-warm-start-updates 4000 --critic-updates 1000 \
    --warm-memory-comparison --output-dir "$OUT/replay-$REPLAY_SEED" \
    > "$OUT/logs/replay-$REPLAY_SEED.log" 2>&1
)
```

This fits separate twins for each frozen representation on complete-episode
returns, clones each pair across all probes, then uses twin-mean Retrace
targets with EMA. It keeps the original twin-min gap scoring. Only prediction
checkpoints are selected, by validation Brier. Each output path must be new;
there is no resume. Keep failed logs and rerun the same seed in a fresh root.

For each replay and model seed, pair the trained and untrained GRU records
in `summary.json`. Check `heldout.next_hit_brier` for the prediction gain;
the **primary gap effect** is trained minus untrained
`heldout.squared_gaps_reward_units.ungated` (negative favors the hypothesis).
The three gated contrasts are secondary. Report the matched full-history
gap and per-head exact-Q RMSE/bias alongside the effects, not as values to
subtract from them. Do not filter runs based on favorable gaps.

Average the three paired deltas *within* each replay, then estimate a mean
and 95% interval across independent replay means. Shots and model seeds
sharing a replay do not increase that sample size. Pick the smallest
meaningful effect and a fixed sample size before the fresh run. The three
pilot gap deltas (+0.047, −0.029, −0.020) give only a rough variance estimate
for power planning; check sensitivity to higher variance. A non-significant
result is not an equivalence claim: for that, require an interval within
predefined practical bounds. Stop at the planned sample size, not when a
result becomes significant.
