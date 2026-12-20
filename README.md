# Allocating Curvature State in Newton–Muon

**Sixian Zeng** · Qiuzhen College, Tsinghua University · [Paper and abstract](https://tianmuliangfeng.github.io/papers/selective-newton-muon/) · [BibTeX](https://tianmuliangfeng.github.io/papers/selective-newton-muon/selective-newton-muon.bib)

[Code](src/selective_newton_muon/) · [Experiments](experiments/REPRODUCTION.md) · [Figures](experiments/figures/) · [Training](experiments/TRAINING.md)

Where does Newton–Muon need to store correlations between input features? A feed-forward layer contracts a wide hidden representation back to the model dimension. Its input second moment, K, can account for much of the optimizer’s persistent state. In Modded GPT at 124M parameters, keeping just the diagonal at this projection cuts total K storage by 57% relative to the block-4 control, with similar validation loss.

Applying the same approximation everywhere changes the comparison. Global diagonal has lower loss than local diagonal in only one of ten paired Modded GPT runs across three sizes. On LLaMA-1B it beats all three local routes at every tested seed and budget, yet Muon still has lower loss in all nine matched comparisons. The repository includes the optimizer implementations, training protocols, measurements and offline analyses behind these results.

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

| Method | Final validation loss ↓ | K state (MiB) | Peak memory (MiB) |
|---|---:|---:|---:|
| Muon | 3.277133 | 0 | 37,703 |
| Local block-4 | 3.262100 | 378.000 | 39,168 |
| Local diagonal | 3.261300 | 162.281 | 38,304 |
| Local identity | 3.266833 | 162.000 | 38,304 |

Losses are means over seeds 2024, 2025 and 2027 in Table 2A. Table 2B uses the earlier matched panel ending in seed 2026. Memory comes from the separate timing runs in Table 3A. The 57% reduction applies to persistent K storage. Peak allocation decreases by 864 MiB. Local identity retains curvature state at the other matrices.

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
