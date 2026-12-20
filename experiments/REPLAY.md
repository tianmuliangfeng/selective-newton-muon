# Short-term refresh effects

Run `python experiments/replay.py` from the repository root with Python 3.10 or later. The check uses the standard library and reads the released measurements. It reproduces the comparisons in Section 7 and Table 4 and checks all 48 values plotted in Figure A11.

Each event has four checkpoint origins and three data orders per origin. The two columns give mean normalized loss increases 16 steps after a refresh. All 12 increases are positive in each cell.

| Study | Data orders | Step 32 → 48 | Step 64 → 80 |
| --- | --- | --- | --- |
| MECH-09R | 0–2 | 0.004962711 | 0.002394765 |
| MDP-05 | 3–5 | 0.004484207 | 0.002324880 |

MECH-09R subtracts the frozen arm's held-out loss from the treated arm's loss and divides by their shared initial loss. MDP-05 uses the recorded event-level endpoint contrast on separate data orders. The estimates stay separate. The file `refresh_harm_replication.csv` summarizes MDP-05 and the exploratory GEO-01B cohort (orders 9–11), so its two series differ from the pair shown in A11.

The script verifies pooled, origin-centered and leave-one-origin-out correlations. For the four MDP-05 tests it enumerates all 1,296 within-origin permutations per test and applies Holm correction. None passes at 0.05. The six exploratory GEO-01B decisions come from the recorded selection criteria. None passed.

The streamed MDP-04 diagnostic uses orders 0–2. Its residual report lists six violations of the 0.01 tolerance among 432 layer observations. The analysis excludes that diagnostic from the direct-effect estimates. The replay windows do not establish an effect on final training loss.
