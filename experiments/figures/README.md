# Redrawing the figures

The script reads the 15 CSV files in [data](data/) and renders the 17 quantitative figures on CPU. Figure 1 is a schematic. The layouts here use separate detail panels in place of insets and omit some annotations.

Run from the repository root with Python 3.10+, NumPy 1.24+ and Matplotlib 3.8+.

```bash
python experiments/figures/plot.py --out outputs/figures
python experiments/figures/plot.py --only 2 6 A10 --format pdf --out outputs/figures
```

The default output is one PNG per figure. The script runs offline and requires no checkpoints.

## Measurements

Each CSV contains the observations or summaries used for the indicated panels. Column names preserve units and identify the comparison. In the GPT tables, `none` removes the activation right factor at the contraction alone. Muon omits the preconditioner at all eligible matrices.

| Figure | Input CSV | Interpretation |
| --- | --- | --- |
| 2 | gpt | Compare final losses within each model size and seed. The block-4 versus Muon pair is an additional contrast. |
| 3, A2 | quality_state | Means and sample SDs for final loss, with mean optimizer state and peak memory in MiB. A2 adds the MALTER-Eq17 reimplementation. |
| 4, A9 | llama | LLaMA 124M endpoints and 1B short-budget curves. Subtract Muon at the same step and seed. |
| 5 | placement | Per-seed factorial effects and single-module differences from the all-identity arm. |
| 6 | global_scope | Global minus local diagonal by pair. Fractions count lower losses under global diagonal. Pair indices are local to each environment. |
| A1 | regimes | Exploratory NanoGPT suites. Cells give mean loss differences from Muon and lower-loss pair counts. |
| A3 | depth | Diagonal minus identity by depth mask, seed and metric. The late window uses three validations on OWT and WikiText-103 and five on FineWeb. |
| A4 | alpha | Seed-level final losses on a fixed coupling grid. The OWT dense route at zero uses the diagonal endpoint. |
| A5 | systems | Four isolated technical repeats per method. Relative changes use the family control in the same runtime. |
| A6 | predictors | Separate confirmatory and exploratory correlation summaries. No predictor passed its selection criterion. |
| A7 | invariance | Median update drift and observed range under coordinate changes. |
| A8 | malt | MALT and MALTER-Eq17 trajectories from paper-based reimplementations. |
| A10 | budgets | LLaMA 1B endpoints from three independently cooled budgets, each with 524,288 tokens per step. |
| A11 | refresh | Normalized effects by checkpoint origin and replay replica. Each study uses its own estimator. |
| S1 | crossing | Linearly interpolated first crossings between adjacent validations. Only the 73 observed crossings out of 81 enter summaries. Blank steps mark censoring. |

## Reading uncertainty

Figures 2, 5 and 6 use two-sided 95% Student t intervals on the paired differences. The shaded loss margin is ±0.002. Remaining mean error bars and ribbons show one sample standard deviation where defined. A7 uses medians and ranges. Technical repeats and replay replicas measure variation within their respective designs.

Figures 3 and A2 use evaluation seeds 2024, 2025 and 2027. Figures A8 and S1 use 2024, 2025 and 2026. Keep these cohorts separate when comparing results.
