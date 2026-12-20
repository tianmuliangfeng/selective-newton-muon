# 48 llama1b 10b multibudget

LLaMA-1B uses three seeds. Each budget (3.251B, 6.969B and 10B tokens) has its own 1,800-step linear cooldown. Shorter budgets branch from the shared training prefix. The protocol uses four H100 80 GB GPUs on one host and at least 101 sequential training shards.

See the [training guide](../../experiments/TRAINING.md) for the environment and parent experiments.
