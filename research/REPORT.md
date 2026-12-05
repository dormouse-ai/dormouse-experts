# Delta experts

2026-12-05.

## Design

One shared base stack; a router sends each token to one of N low-rank corrections.

```
h' = h + U_r V_r h,   r = argmax(router(h))
```

Router: a linear map to N logits, softmax, top-1, with a load-balance term so the experts do
not collapse onto a few tokens.

## Measured

| model | params | file (2 bits) | loss @1200 steps |
|---|---|---|---|
| 3x12 dense | 18.3M | 4.6 MB | 6.290 |
| 3x12 + 32 experts rank 32 | 19.1M | 4.8 MB | 6.126 |

One seed, 1200 steps, equal compute. The improvement is 2.6% relative.

## Caveats

- 1200 steps measures convergence speed as much as final quality. A 10k-step comparison is
  the next run and may shrink the gap.
- The router adds 0.11 MFLOP/token and the delta 2.2, against 636 for the base at 106M:
  0.4% total. Sparsity is not a speed lever.
- Experts must all be resident at inference, so capacity is paid in RAM, not FLOPs.

## The bug this work produced

The first "sparse" arm ran dense for its whole life because the config key was not in the
parser. Nothing in the log said so: the model trained, the loss fell, and the numbers looked
plausible. The fix is a regression test that reads a shipped config and asserts the expert
count, which is the only kind of check that catches a silently ignored key.
