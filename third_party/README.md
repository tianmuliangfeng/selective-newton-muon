# Upstream code and data

The offline [table checks](../experiments/REPRODUCTION.md) and [replay checks](../experiments/REPLAY.md) use the distributed measurements. They require no upstream checkout.

## Reproducing training runs

Follow the [training guide](../experiments/TRAINING.md) to obtain [Newton-Muon at the reference revision](https://github.com/zhehangdu/Newton-Muon/tree/df78af0db523d8bceb25af4919a3e3e7082b80f3) and the matching token shards. Controllers read `SNM_OFFICIAL_REPO`. The default local checkout under `third_party/Newton-Muon-official-r0/` is ignored by Git. Use Linux with LF line endings for the reference sources. Some controllers verify the byte content of individual files before deriving a trainer.

Keep the 50-shard and long-budget data directories separate. The short training example checks the exact number of shards. The long-budget schedule needs at least 101 sequential training shards.

## Attribution

[Third-party notices](../THIRD_PARTY_NOTICES.md) map the adaptations and preserved sources to their upstream projects. License texts for Modded-NanoGPT, Newton-Muon, Moonlight and NorMuon are in [licenses](licenses/). The [NanoGPT license](../backends/nanogpt/LICENSE) and [Mousse notice](../scripts/45_r1_mousse_strong_baseline/THIRD_PARTY_NOTICES.md) are kept with the corresponding implementations.
