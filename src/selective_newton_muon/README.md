# Newton–Muon matrix updates

The [optimizer module](optimizers.py) implements the input second-moment representations in Section 3. `CProjKModeNewtonMuon` selects the representation at weights named `.mlp.c_proj.weight` and keeps the full representation at other eligible matrices. `cproj_k_layers` restricts the choice to specific zero-based layer indices. An empty sequence selects all contraction layers.

## Try one update on CPU

Use Python 3.10+ and PyTorch 2.3 or newer. From the repository root, start Python with `PYTHONPATH=src python` in Bash or `$env:PYTHONPATH = "src"` followed by `python` in PowerShell. Then run the example below.

```python
import torch
from selective_newton_muon import CProjKModeNewtonMuon

for mode in ("none", "diag", "block4", "full"):
    torch.manual_seed(0)
    layer = torch.nn.Linear(16, 4, bias=False)
    weight = layer.weight
    before = weight.detach().clone()
    optimizer = CProjKModeNewtonMuon(
        [weight],
        param_to_module={weight: layer},
        param_to_name={weight: "transformer.h.0.mlp.c_proj.weight"},
        cproj_k_mode=mode,
        ns_compute_dtype="float32",
    )
    x = torch.randn(32, 16)
    layer._last_input = x.detach()
    layer(x).square().mean().backward()
    optimizer.step()
    assert torch.isfinite(weight).all() and not torch.equal(before, weight)
    print(mode, optimizer.last_stats["k_state_bytes"])
```

Each variant sees the same weights and inputs. The example supplies the current activation explicitly through `_last_input`. In a training loop refresh this field on every forward pass and clear gradients between updates.

| Mode | Representation at the projection | Bytes in this example |
|---|---|---:|
| `none` | Identity | 0 |
| `diag` | Two length-16 vectors | 128 |
| `block4` | Four 4 × 4 blocks per buffer | 768 |
| `full` | Dense 16 × 16 matrices | 3,072 |

The byte counts follow this implementation’s buffer accounting, including the identity buffers for the block and full cases. They describe a single layer. The [systems tables](../../experiments/REPRODUCTION.md) use measurements from the dedicated training implementations. For the exact GPT and LLaMA recipes, see the [training guide](../../experiments/TRAINING.md).
