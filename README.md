# dormouse-experts

Delta experts buy capacity in **bytes**, not in compute. A router sends each token to one of
N tiny low-rank corrections on a shared base, so the file grows by a few percent while the
per-token FLOPs stay flat.

![experts](figures/experts.png)

## Measured

Three shared blocks, twelve passes each, 1200 steps, same data:

| model | parameters | file at 2 bits | loss |
|---|---|---|---|
| dense | 18.3M | 4.6 MB | 6.290 |
| **+ 32 delta experts (rank 32)** | **19.1M** | **4.8 MB** | **6.126** |

**-0.164 loss for +4% bytes**, at unchanged compute.

## Why not a mixture of full experts

A full MoE copies whole blocks, which multiplies both bytes and (if several are active)
compute. A delta expert is a rank-32 correction:

```
expert_i(h) = base(h) + U_i V_i h,      U_i, V_i in R^{d x 32}
```

At width 512 a rank-32 delta is about 33k parameters, so 32 of them cost 1.1M, a fifth of the
base. Scaling that ratio is the interesting part:

| capacity ratio | total params at 100M active | file at 2 bits | compute |
|---|---|---|---|
| 1x (dense) | 100M | 25 MB | 100M |
| 4x | 400M | 100 MB | 100M |
| **10x** | **1B** | **250 MB** | **100M** |
| 30x | 3B | 750 MB | 100M |

That is the only mechanism we have that raises capacity without raising the per-token cost.

## What it does not buy

- **Speed.** The router and the delta add about 0.4% FLOPs; nothing gets faster.
- **Smaller files.** Every expert must be stored, so the file grows.
- **Knowledge.** An expert specialises what the model already saw; it cannot add facts.

## The failure this repo exists to prevent

The first run of this arm looked "sparse" and ran **dense**: the config key was absent from
the parser, so the experts were never constructed. The loss difference we first reported was
noise from a different seed. There is now a regression test that reads a real config file and
asserts the expert count, because a key that is not parsed is a feature that silently does
nothing.

## Files

| path | what |
|---|---|
| `src/delta.py` | the router, the low-rank corrections, the load-balance loss |
| `figures/make.py` | the figure above |
| `research/REPORT.md` | the write-up and the next experiment |
