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

For GPT-124M, replacing block-4 with the diagonal route reduces persistent
activation second-moment (K) storage from 378 to 162.28125 MiB, or about
57%. The corresponding peak memory changes from 39,168 to 38,304 MiB.
Panel 3C uses the recorded fixed-batch measurements and checks that the two
reported capacity limits are adjacent. This CPU check does not repeat GPU
training, timing or memory-capacity searches.
