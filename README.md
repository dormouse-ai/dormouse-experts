# dormouse-experts

Delta experts buy capacity in **bytes**, not in compute. A router sends each token to one of
N tiny low-rank corrections on a shared base, so the file grows by a few percent while the
per-token FLOPs stay flat.

Paper: [`paper/main.pdf`](paper/main.pdf).

![experts](figures/experts.png)

## Result

Three shared blocks, twelve passes each, 1200 steps, same data, **one seed**:

| model | parameters | file at 2 bits | loss |
|---|---|---|---|
| dense | 18.3M | 4.6 MB | 6.290 |
| **+ 32 delta experts (rank 32)** | **19.1M** | **4.8 MB** | **6.126** |

**-0.164 loss for +4% bytes**, at unchanged compute. That is 2.6% relative. A 1200-step run
measures convergence speed as much as final quality; a longer comparison is the next run and
may shrink the gap.

## Why delta experts

A full mixture of experts copies whole blocks, which multiplies both bytes and, when several
are active, compute. A delta expert is a rank-32 correction on the same base:

```
expert_i(h) = base(h) + U_i V_i h,      U_i, V_i in R^{d x 32}
```

The measured model grows from 18.3M to 19.1M parameters.

The scaling table below is arithmetic from the parameter counts, not a measurement:

| capacity ratio | total params at 100M active | file at 2 bits | compute |
|---|---|---|---|
| 1x (dense) | 100M | 25 MB | 100M |
| 4x | 400M | 100 MB | 100M |
| **10x** | **1B** | **250 MB** | **100M** |
| 30x | 3B | 750 MB | 100M |

## What it does not buy

- **Speed.** The router and the delta add about 0.4% FLOPs; nothing gets faster.
- **Smaller files.** Every expert must be stored, so the file grows.
- **Knowledge.** An expert specialises what the model already saw; it cannot add facts.
- **A settled result.** One seed and 1200 steps. Treat the gap as a signal to reproduce, not a
  converged number.

## The failure this repository exists to prevent

The first run of this arm looked "sparse" and ran **dense**: the config key was absent from
the parser, so the experts were never constructed. The loss difference we first reported was
noise from a different seed. There is now a regression test that reads a real config file and
asserts the expert count, because a key that is not parsed is a feature that silently does
nothing.

## Prior art

Mixture-of-experts routing and low-rank adaptation both predate this work:

- *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*,
  Shazeer et al., [arXiv:1701.06538](https://arxiv.org/abs/1701.06538).
- *Switch Transformers*, Fedus, Zoph and Shazeer,
  [arXiv:2101.03961](https://arxiv.org/abs/2101.03961).
- *LoRA: Low-Rank Adaptation of Large Language Models*, Hu et al.,
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

A per-token low-rank correction is close to a routed LoRA. No novelty is claimed for either
ingredient; the measurement is the combination on a looped base.

## Files

| path | what |
|---|---|
| `src/delta.py` | the router, the low-rank corrections, the load-balance loss |
| `figures/make.py` | the figure above |
| `research/REPORT.md` | the write-up and the next experiment |
