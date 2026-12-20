# Measurement files

The CSVs preserve reported observations or derived statistics at their original precision. The release groups them by experiment and omits machine paths, device identifiers, upload metadata and internal reports. Experiment numbers correspond to the folders in [scripts](../scripts/). The [checksum list](../experiments/SHA256SUMS) covers these CSVs, the figure data, the reference table and frozen numerical inputs.

| Directory | Contents |
|---|---|
| [Discovery](results/01_discovery_regime_map/) | Exploratory NanoGPT runs across five settings. Keep the suites separate. |
| [Main comparisons](results/02_main_quality/) | Validation losses, learning curves, matched controls and the fresh-seed comparison. |
| [Robustness](results/03_robustness_and_controls/) | Coupling grids, depth masks, block-coordinate diagnostics and placement controls. |
| [Mechanism](results/04_mechanism/) | Matched replay observations, contrasts and exploratory predictor summaries. |
| [Systems](results/05_systems/) | Timing repeats, fixed-batch memory, learning-rate sensitivity and capacity boundaries. |
| [Supporting measurements](supporting/) | Numerical diagnostics for MDP-04 and confirmatory replay units for MDP-05. |

The [table guide](../experiments/REPRODUCTION.md) describes the joins and estimators used for Tables 2 and 3. See the [replay guide](../experiments/REPLAY.md) for the unit of analysis in Table 4 and Figure A11. The [figure index](../experiments/figures/) distinguishes plotted summaries from per-seed observations.
