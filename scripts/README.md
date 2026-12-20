# Experiment controllers

Start with the [training guide](../experiments/TRAINING.md) for a complete example. Numbers are the experiment identifiers in the data files. Some controllers build trainers from pinned upstream sources. Keep the directory layout and line endings unchanged.

| Family | Entry points |
|---|---|
| Exploratory NanoGPT | 01–04, 06 and the [backend](../backends/nanogpt/) cover model size, token budgets, batch sizes, data preparation and K structure. |
| Modded GPT | 14–16 build the reference trainer and the 124M comparison. 43 and 44 adapt the 275M and 455M recipes. 50 and 51 implement global diagonal. |
| LLaMA-SwiGLU | 17 and 20 run 124M and 1B. 48 branches the cooldown schedule. 52 and 56 add global diagonal. |
| Baselines | 19, 45 and 49 implement the additional 124M optimizers. [55](55_r1_fresh_seed_baseline_fairness/) separates selection and evaluation seeds. 54 and 57 implement the two LLaMA Moonlight cohorts. |
| Controls | 21, 22, 24, 25, 28, 29, 41 and 53 cover the host comparison, coupling, depth and module placement. |
| Systems | 18, 20, 39 and 42 measure memory, throughput, sensitivity and capacity. Concurrent quality runs are excluded from timing comparisons. |
| Replay and diagnostics | 27, 30–37, 40, 46, 47, 47b and [streaming diagnostics](mdp_refresh_streaming/) cover checkpoint analysis, short rollouts, refresh interventions and coordinate changes. |

The [Bash launchers](../commands/) are for Linux. Read each controller's argument list, runtime checks and input requirements before launching. Some later studies require the checkpoints, data inventories or per-run files produced by earlier studies. Archived export analyzers expect full logs from those runs. The compact [measurement tables](../core-results/) are intended for the offline analyses in [experiments](../experiments/REPRODUCTION.md).

The LLaMA example disables W&B. Other training protocols can require a configured W&B account and may log online by default. Select disabled mode where supported or configure your own project before running them. Keep credentials outside this repository.
