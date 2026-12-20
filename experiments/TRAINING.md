# Training on FineWeb

This example retrains the four LLaMA-SwiGLU 124M methods in Table 2A, one
after another on a single GPU. For a [CPU check of the recorded results](REPRODUCTION.md),
skip training entirely.

## Setup

Use Bash from the repository root on Linux x86-64. The reference runs used
an NVIDIA H100 80 GB and PyTorch 2.8.0 with CUDA 12.6. Use a compatible
driver, a C compiler and Python 3.10. The example uses separate directories
for the upstream checkout, environment and training outputs. Run all blocks
in the same shell.

```bash
set -euo pipefail
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install triton==3.4.0 numpy==2.2.6 huggingface-hub

export CUDA_VISIBLE_DEVICES=0
export SNM_OFFICIAL_REPO="$PWD/third_party/Newton-Muon-official-r0"
export SNM_RESULTS_ROOT="$PWD/runs"
git clone https://github.com/zhehangdu/Newton-Muon.git "$SNM_OFFICIAL_REPO"
git -C "$SNM_OFFICIAL_REPO" checkout --detach df78af0db523d8bceb25af4919a3e3e7082b80f3
python "$SNM_OFFICIAL_REPO/data/cached_fineweb10B.py" 50
```

The [upstream downloader](https://github.com/zhehangdu/Newton-Muon/blob/df78af0db523d8bceb25af4919a3e3e7082b80f3/data/cached_fineweb10B.py)
fetches [FineWeb10B GPT-2 tokens](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2)
directly. Tokenization is already complete. This experiment expects exactly
50 training shards (`000001`–`000050`) and one validation shard (`000000`) under
`$SNM_OFFICIAL_REPO/data/fineweb10B/`. Allow 10.2 GB for the shards plus
space for the environment and per-method checkpoints. The trainer reads
the binary headers and unsigned 16-bit token IDs in shard order.

## Run one seed

The [controller](../scripts/17_llama_swiglu_validation/run_llama_swiglu_validation.py)
launches the [trainer](../scripts/17_llama_swiglu_validation/train_llama_swiglu.py)
with the upstream Triton kernels. Experiment tracking is disabled. The first
command below that invokes the controller prints the plan without using a
GPU. Preflight checks the runtime, data inventory and identical initialization
across methods. The 34-step smoke test reaches the first K refresh at step 32.

```bash
seed=2026
mkdir -p "$SNM_RESULTS_ROOT"
out=$(mktemp -d "$SNM_RESULTS_ROOT/llama124m-$seed.XXXXXXXX")
run=(python scripts/17_llama_swiglu_validation/run_llama_swiglu_validation.py
     --official-repo "$SNM_OFFICIAL_REPO" --python-exe "$VIRTUAL_ENV/bin/python"
     --output-root "$out" --seed "$seed" --wandb-mode disabled
     --methods down_diag down_none newton_full muon)
"${run[@]}" --dry-run
"${run[@]}" --preflight
"${run[@]}" --numerical-smoke
```

Start the four full training runs with the smoke manifest from this seed.
Keep the data directory, source and runtime unchanged.

```bash
"${run[@]}" --smoke-manifest "$out"/*_smoke_seed"$seed"/llama_manifest.json
cat "$out"/*_formal_seed"$seed"/llama_swiglu_summary.csv
```

Each method trains for 6,200 updates of 512 sequences of length 1,024
(device batch 64), totaling 3,250,585,600 tokens. The controller validates
every 100 steps on 10,485,760 tokens. To train the complete cohort, repeat
both run blocks with `seed=2024` and `seed=2025`, generating a fresh smoke
manifest for each seed.

## Check the runs

Look for `status` equal to `completed` in the formal directory's
`llama_manifest.json`. Each method directory contains `metrics.csv`,
`summary.json` and `checkpoint_latest.pt`. Compare the batch CSV's
`final_val_loss` and `k_state_mib` with the [recorded endpoints](../core-results/results/02_main_quality/ex17_llama_124m/llama_multiseed_run_summary.csv).

| Method | Seed 2026 loss | Three-seed mean | Persistent K (MiB) |
| --- | ---: | ---: | ---: |
| `down_diag` | 3.266387 | 3.266926 | 162.1875 |
| `down_none` | 3.265030 | 3.266973 | 162 |
| `newton_full` | 3.265602 | 3.266853 | 546 |
| `muon` | 3.266205 | 3.267578 | 0 |

Losses can vary with hardware and kernel versions. The K sizes follow from
the tensor shapes. New runs stay under `$SNM_RESULTS_ROOT`. The CPU check
always reads the released measurements.

## Other training entry points

| Comparison | Controllers |
| --- | --- |
| GPT-124M | [Fresh-seed baselines](../scripts/55_r1_fresh_seed_baseline_fairness/run_fresh_seed_suite.py) and [global diagonal](../scripts/50_r1_global_activation_diag/run_global_diag_suite.py) |
| GPT-275M and GPT-455M | [275M](../scripts/43_newton_muon_record28_275m/run_record28_suite.py), [455M](../scripts/44_newton_muon_record17_455m/run_record17_suite.py) and [global diagonal](../scripts/51_moddedgpt_global_diag_scale/run_global_diag_scale_suite.py) |
| LLaMA-124M and 1B | [Global diagonal](../scripts/52_llama_global_diag_scale/run_llama_global_diag_suite.py) and [independently tuned Moonlight](../scripts/54_llama_moonlight_multiscale_multibudget/run_suite.py) |
| LLaMA-1B through 10B tokens | [Core routes](../scripts/48_llama1b_10b_multibudget/run_formal.py), [global diagonal](../scripts/56_llama1b_10b_global_diag/run_formal.py) and [Moonlight](../scripts/57_llama1b_10b_moonlight/run_suite.py) |

These controllers have separate data, GPU and checkpoint requirements.
Consult the corresponding [launch scripts](../commands/) before scheduling
them. The [10B-token protocol](../scripts/48_llama1b_10b_multibudget/formal_contract.json)
uses four H100s and at least 101 consecutive training shards. For that
protocol, use a separate upstream checkout and run its
`python data/cached_fineweb10B.py 103` from the checkout root. Adding these
shards to the 124M example would fail its exact shard-count check.


## Exploratory datasets

The NanoGPT depth checks in Figure A3 also use [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) and [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext). Obtain them under the upstream terms. From the repository root, the following commands create GPT-2 token streams for the 50M-token settings.

```bash
python -m pip install tiktoken datasets pyarrow
python scripts/04_dataset_generalization/prepare_openwebtext_gpt2.py \
  --output-dir backends/nanogpt/data/openwebtext_gpt2_50m \
  --max-train-tokens 50000000 --max-val-tokens 1000000 --val-fraction 0.01
python scripts/04_dataset_generalization/prepare_wikitext103_gpt2.py \
  --output-dir backends/nanogpt/data/wikitext103_gpt2_50m \
  --source hf-parquet --max-train-tokens 50000000 --max-val-tokens 1000000
```

OpenWebText streams the training split in dataset order and selects every hundredth document for validation until the cap. WikiText uses the separate training and validation splits. The scripts write unsigned 16-bit IDs to `train.bin` and `val.bin`. Check the token counts and record the dataset revision when repeating these experiments. Upstream content and ordering may change.

See [the controller index](../scripts/) for additional families. The optional dependencies in [pyproject.toml](../pyproject.toml) cover data processing and analysis. The pinned training stacks are specific to each protocol.
