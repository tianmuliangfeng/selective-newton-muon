# Allocating Curvature State in Newton–Muon

**Sixian Zeng** · Qiuzhen College, Tsinghua University · [Paper and abstract](https://tianmuliangfeng.github.io/papers/selective-newton-muon/) · [BibTeX](https://tianmuliangfeng.github.io/papers/selective-newton-muon/selective-newton-muon.bib)

[Code](src/selective_newton_muon/) · [Experiments](experiments/REPRODUCTION.md) · [Figures](experiments/figures/) · [Training](experiments/TRAINING.md)

How much of the input second moment *K* does Newton–Muon need to store? The full matrix grows quadratically with input width, making feed-forward output projections especially costly. **Local Identity** skips preconditioning at these projections, while **Local Diagonal** keeps only the diagonal of *K* there. Both preserve Newton–Muon preconditioning elsewhere. **Global Diagonal** uses the diagonal approximation at every eligible matrix.

In [Modded GPT-124M](#reading-the-gpt-124m-results), both local variants reduced persistent *K* storage by 57% and peak GPU memory by 2.2% relative to the four-block Newton–Muon control. In [LLaMA-1B](#llama-1b-memory-and-capacity), peak memory fell by 17.8% at a per-device batch size of 8 and by 8.6% at 32 relative to our full-*K* Newton–Muon control. Local Diagonal achieved lower mean validation loss than Global Diagonal at all three Modded GPT sizes. The order reversed at all three LLaMA-1B budgets, where Muon achieved lower loss than both diagonal variants in all nine seed–budget pairs.

## Find a result

| Paper | Code and evidence |
|---|---|
| Section 3 · Allocating activation second moments | [Matrix optimizers and K representations](src/selective_newton_muon/optimizers.py), [GPT implementation](scripts/15_official_newton_muon_r1/r1_source_builder.py), [LLaMA trainer](scripts/17_llama_swiglu_validation/train_llama_swiglu.py) |
| Section 4 · Experimental design | [Data, training and evaluation](experiments/TRAINING.md), [seed selection](scripts/55_r1_fresh_seed_baseline_fairness/) |
| Section 5 · Table 2 and Figures 2–6 | [Seed-level losses](core-results/results/02_main_quality/), [module placement](scripts/53_r1_matched_diag_module_placement/), [paired comparisons](experiments/reproduce.py) |
| Section 6 · Table 3 and Figure A5 | [Throughput, memory and capacity](core-results/results/05_systems/), [measurement protocols](experiments/REPRODUCTION.md#table-3--systems-measurements) |
| Section 7 · Table 4 and Figures A6 and A11 | [Refresh replay and predictor tests](experiments/REPLAY.md), [replay measurements](core-results/results/04_mechanism/) |
| Appendices A–H | [Quantitative figure index](experiments/figures/README.md), [allocation and sensitivity controls](core-results/results/03_robustness_and_controls/) |

## Reproduce the main comparisons

Run these commands from the repository root with Python 3.10 or later. They use the standard library on CPU and work offline without checkpoints or training data.

```bash
python experiments/verify.py
python experiments/reproduce.py
python experiments/replay.py
```

The first command checks the distributed data against their SHA-256 digests. The second prints a tab-separated table and ends with `Verified 67 results against Tables 2 and 3.` It computes losses, paired differences, confidence intervals and systems summaries from the [measurement files](core-results/). The [reference values](experiments/paper_values.tsv) are used only for comparison. The third command checks 48 replay observations and repeats the four confirmatory permutation tests.

### Reading the GPT-124M results

| Method | Final validation loss ↓ | K state (MiB) ↓ | Peak GPU memory (MiB) ↓ |
|---|---:|---:|---:|
| Muon | 3.277133 | 0 | 37,703 |
| Newton–Muon (block-4) | 3.262100 | 378.000 | 39,168 |
| Local Diagonal | 3.261300 | 162.281 | 38,304 |
| Local Identity | 3.266833 | 162.000 | 38,304 |

Losses are means over seeds 2024, 2025 and 2027 in Table 2A. Table 2B uses the earlier matched panel ending in seed 2026. In the separate timing runs in Table 3A, both local variants reduced persistent *K* storage by **57%** and peak GPU memory by **864 MiB (2.2%)** relative to the four-block Newton–Muon control.

### LLaMA-1B memory and capacity

| Method | Peak at batch 8 (MiB) ↓ | Peak at batch 32 (MiB) ↓ | Maximum per-device batch ↑ |
|---|---:|---:|---:|
| Muon | 26,906 | 65,409 | 39 |
| Newton–Muon (full K) | 35,982 | 74,484 | 34 |
| Local Diagonal | 29,561 | 68,062 | 37 |
| Local Identity | 29,560 | 68,061 | 37 |

The Newton–Muon control stores the full *K* matrix at the feed-forward output projections. Relative to this control, both local variants reduced peak GPU memory by **17.8%** in the batch-8 timing runs and **8.6%** in the fixed batch-32 measurements. In a separate capacity test, both increased the largest successful per-device batch size from **34 to 37**. Muon stores no activation second moments and had the lowest measured peak on both models. See the [measurement protocols and calculations](experiments/REPRODUCTION.md#peak-gpu-memory-reductions).

## Redraw the figures

```bash
python -m pip install -r experiments/figures/requirements.txt
python experiments/figures/plot.py --out outputs/figures
```

The [plotting script](experiments/figures/plot.py) produces 17 PNGs from the included numerical series and summaries. It simplifies the layout of some panels. Figure 1 is a schematic.

## Training and evaluation

The [training guide](experiments/TRAINING.md) walks through a four-method LLaMA-124M comparison on FineWeb, starting with the pinned upstream code and token shards. It includes a dry run, a numerical smoke test and a full training command. The reference setup uses Linux and an H100 with 80 GB of memory. Larger experiments have separate hardware and checkpoint requirements.

## Licenses

| Material | Terms |
|---|---|
| Original code | [MIT](LICENSE) |
| Original measurements and numerical summaries | [CC BY 4.0](experiments/DATA-LICENSE.md) |
| Third-party implementations, datasets and dependencies | [Upstream licenses and notices](THIRD_PARTY_NOTICES.md) |

The paper and its illustrations are outside both grants.

## Citation

Please cite the [manuscript](https://tianmuliangfeng.github.io/papers/selective-newton-muon/) using the BibTeX below or the [citation metadata](CITATION.cff).

```bibtex
@misc{zeng2026allocating,
  author = {Zeng, Sixian},
  title = {{Allocating Curvature State in Newton–Muon}},
  year = {2026},
  note = {Manuscript},
  url = {https://tianmuliangfeng.github.io/papers/selective-newton-muon/}
}
```
