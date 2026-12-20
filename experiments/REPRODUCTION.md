# Reproducing the FineWeb tables

From the repository root, run

```sh
python experiments/reproduce.py
```

The script uses Python 3.10+ and the standard library. It reads the released
[measurements](../core-results/results/) on CPU. No GPU, network access or
training dataset is required.

The program writes tab-separated results to standard output and reports
`Verified 67 results against Tables 2 and 3.` on standard error. Redirect
standard output to save a table. The program exits with a nonzero status on
missing inputs, inconsistent seed sets, unbalanced repeats or a discrepancy
with [the paper values](paper_values.tsv) at the displayed precision. The
reference file supplies expected values only. All calculations use the CSV
measurements before rounding.

## Table 2 · Final validation loss

Each observation is the final validation loss for a method and seed at a
specified budget. Lower is better. For paired comparisons, the script joins
by seed and subtracts the second method from the first. It reports the mean
difference, a two-sided 95% Student *t* interval and the fraction of pairs
in which the first method has lower loss. The standard error is the sample
standard deviation of the differences divided by the square root of the
number of pairs.

| Panel | Output in the value column | Records in `02_main_quality` |
| --- | --- | --- |
| 2A | Mean and sample standard deviation by local route | GPT ex55, ex43, ex44 and LLaMA ex17, ex56 |
| 2B | Global and local diagonal means, followed by their paired comparison | GPT ex50, ex51, ex43, ex44 and LLaMA ex52, ex17, ex56 |
| 2C | Mean and sample standard deviation at each LLaMA-1B budget | ex56 |
| 2D | Global diagonal or Moonlight compared with Muon | LLaMA-124M ex52, ex54, ex17 and LLaMA-1B ex56, ex57 |
| 2E | Each Moonlight cohort compared separately with matched Muon endpoints | ex57 and ex54, each paired with ex56 |

GPT-124M uses seeds 2024, 2025 and 2027 in 2A and seeds 2024, 2025 and
2026 in 2B. This accounts for the two local diagonal means, 3.261300 and
3.261100. GPT-275M uses all four seeds from 2024 through 2027. All remaining
comparisons use 2024, 2025 and 2026. The control is block-4 for GPT and
full-K for LLaMA. The identity route is labeled `none`, `selective_none` or
`down_none` in the records.

Across three LLaMA-1B budgets and three seeds, global diagonal beats each
of the three local curvature routes in every pair (27/27). Muon beats
global diagonal in 9/9 and the long-budget Moonlight cohort in 9/9.
The independent Moonlight cohort contributes only to the separate comparison
in 2E at 3.251B and 6.969B tokens. The counts describe paired observations
across budgets that share seeds.

## Table 3 · Systems measurements

Throughput is in thousands of tokens per second and memory is in MiB.
The timing panels use four balanced technical repeats per method. The
script checks that each method occupies each position once.

| Panel | Output in the value column | Measurements in `05_systems` |
| --- | --- | --- |
| 3A | Throughput, peak memory, persistent K state | ex39, 512 timed updates of 524,288 tokens divided by median training time, median peak memory and reported K state |
| 3B | Throughput, timed peak memory | ex42, medians at device batch 8 |
| 3C | Peak memory, optimizer state, K state, last successful batch / first out-of-memory batch | ex39, fixed device batch 32, joined to the adjacent capacity boundaries in ex20 |

### Peak GPU memory reductions

The script reports peak memory in MiB. To recover the percentages in the
[README](../README.md#reading-the-gpt-124m-results), compute
`100 × (1 − variant_peak / control_peak)` for each local variant within
the same panel. Use the unrounded measurements below and round the final
percentage once to one decimal place. Each denominator is the Newton–Muon
control for that panel. The `muon` rows give a separate baseline.

| Panel | Peak in MiB by method | Newton–Muon control | Local Identity | Local Diagonal |
| --- | --- | --- | ---: | ---: |
| 3A · Modded GPT-124M | Median [`peak_memory_mib`](../core-results/results/05_systems/ex39_r1_efficiency/training_benchmark_runs.csv) | `block4` | `none` · 2.2% | `diag` · 2.2% |
| 3B · LLaMA-1B, batch 8 | Median [`timed_training_peak_allocated_mib`](../core-results/results/05_systems/ex42_llama1b_efficiency/raw_runs.csv) | `newton_full` | `down_none` · 17.8% | `down_diag` · 17.8% |
| 3C · LLaMA-1B, batch 32 | [`peak_allocated_mib`](../core-results/results/05_systems/ex39_r1_efficiency/fixed_batch_memory.csv) by `source_method` at `device_batch_size=32` | `newton_full` | `down_none` · 8.6% | `down_diag` · 8.6% |

In 3A, both variants reduce peak memory from 39,168 to 38,304 MiB, a
saving of 864 MiB (2.2%). The **57%** figure measures persistent storage
for activation second moments. Apply the same formula to
[`median_k_state_mib`](../core-results/results/05_systems/ex39_r1_efficiency/training_benchmark_summary.csv)
and round to a whole percent. The four-block control stores 378 MiB,
Local Identity stores 162 MiB and Local Diagonal stores 162.28125 MiB.

### LLaMA-1B capacity

Table 3C pairs the fixed batch-32 measurements with a
[separate capacity search](../core-results/results/05_systems/ex20_llama1b_exact_capacity/exact_boundaries.csv).
The largest successful per-device batch size (`max_success_device_batch`)
was 34 for the full-K control, 37 for each local variant and 39 for Muon.
The script checks that `first_oom_device_batch` is exactly one larger for
each method. All checks use saved records and run on CPU.
