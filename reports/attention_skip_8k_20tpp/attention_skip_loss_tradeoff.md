# Evaluation Speedup and Loss Degradation

Comparison at approximately 50% of attention layers skipped.

| Model | Layers skipped | Baseline loss | AD=0.0 speedup | ILD=0.8 speedup | AD=0.0 loss increase | ILD=0.8 loss increase | AD=0.0 loss increase (%) | ILD=0.8 loss increase (%) | Reduction in loss degradation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 271M | 7/13 (53.8%) | 2.7120 | 1.773x | 1.759x | 2.1913 | 0.6466 | 80.80% | 23.84% | 70.49% |
| 504M | 9/17 (52.9%) | 2.5063 | 1.802x | 1.800x | 2.6750 | 0.8276 | 106.73% | 33.02% | 69.06% |
| 906M | 12/23 (52.2%) | 2.2696 | 1.665x | 1.664x | 2.7159 | 0.7914 | 119.67% | 34.87% | 70.86% |

## Methodology

- Baseline loss: AD=0.0 with zero attention layers skipped.
- Loss is mean negative log-likelihood in nats/token.
- Loss increases are relative to the common baseline within each model size.
- Speedup is relative to the same checkpoint without attention skipping.
- Evaluation wall-clock time excludes model loading.
- All evaluations use 240 LongBench examples, best-reference policy, and 8K context.
- Nonzero dropout rates represent linear ILD endpoints.
