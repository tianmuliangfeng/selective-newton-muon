# Experiment 55 · Fresh-seed comparison at 124M parameters

Six baselines used seed 2026 during configuration selection. To separate
selection from evaluation, Experiment 55 fixes all ten configurations and
runs each method on seed 2027. The paired comparison combines these runs with
the original measurements for seeds 2024 and 2025. The original 2024–2026
panel remains in [accepted_inputs](accepted_inputs/).

## CPU check

From the repository root, use Python with the standard library to reproduce
the two-seed sensitivity analysis.

```bash
suite=scripts/55_r1_fresh_seed_baseline_fairness
python -B "$suite/analyze_fresh_seed_panel.py" \
  --run-dir runs/ex55-cpu --historical-only \
  --contract "$suite/ex55_contract.json" \
  --historical-panel "$suite/accepted_inputs/historical_panel.csv" \
  --output-dir runs/ex55-cpu/analysis
```

The analyzer checks the panel checksum and all 30 historical rows. It writes
`leave_selection_seed_out_2024_2025.csv` and `analysis_preformal_manifest.json`
under `runs/ex55-cpu/analysis`. The CSV reports descriptive means and ranges
for ten methods. The mean final validation losses for the local diagonal and
block-4 variants are 3.26060 and 3.26195, respectively. With two seeds, the
analysis omits confidence intervals and significance tests.

## Training on seed 2027

Use the training environment and Newton-Muon checkout described in the
[training guide](../../experiments/TRAINING.md). The controller checks the first
50 FineWeb training shards and the validation shard. The MALT worker also
checks the source and data records from the Experiment 49 pilot. Run that
pilot once using the same checkout and data directory, or reuse its complete
local outputs.

```bash
export EX49_RUN_DIR="$PWD/runs/ex49-pilot"
WANDB_MODE=disabled bash commands/49_r1_malt_strong_baseline/20260807_ex49_r1_malt_strong_baseline.sh pilot
export EX55_MALT_PILOT_SELECTION="$EX49_RUN_DIR/pilot/analysis/pilot_selection_verified.json"
export EX55_RUN_DIR="$PWD/runs/ex55"
wrapper=commands/55_r1_fresh_seed_baseline_fairness/20260817_ex55_r1_fresh_seed_baseline_fairness.sh
bash "$wrapper" all
```

If Experiment 49 wrote a numbered analysis directory, point
`EX55_MALT_PILOT_SELECTION` at the certificate in that directory. The first
preflight checks both selected cells and learning rates against the archived
choices, checks all twelve pilot source manifests, and verifies that the
data inventory matches. A different winner stops the run. The controller
copies the verified records into `EX55_RUN_DIR` so that subsequent stages
can resume with `bash "$wrapper" resume`.

The original launcher uses GPU 1 and runs the ten methods sequentially.
Each formal run takes 6,200 steps and uses 10,485,760 validation tokens.
The suite records quality and optimizer state. It excludes timings and
disables W&B by default. Keep all ten checkpoints until the final
verification has checked their sizes and SHA-256 digests.

The files in [accepted_inputs](accepted_inputs/) contain the historical panel,
the Experiment 19 selection table, and the Experiment 45 and 49 selection
records. The two JSON records retain the pilot manifest digests and omit
machine-specific paths. [ex55_contract.json](ex55_contract.json) records
the SHA-256 digests of the four distributed inputs and the worker code.
