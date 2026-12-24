# Results, 2026-12-23

No trained policy beat the simple rules, so the live model stays.

## Development periods, 2013 to 2022

Average over 300 random groups of five large companies, after 0.1% fees. Each
policy is trained only on the years before the period it is tested on.

| Strategy | Growth a year | Sharpe | Worst fall | Turnover a year |
|---|---|---|---|---|
| Equal weights, monthly | 15.3% | 0.84 | -23.2% | 0.5x |
| Buy and hold | 15.9% | 0.84 | -23.3% | 0x |
| `direct`, risk 1 | 13.6% | 0.67 | -24.4% | 22.3x |
| `ppo`, risk 1 | 13.2% | 0.81 | -21.6% | 2.4x |
| `steady`, risk 1 | 14.5% | 0.83 | -22.6% | 1.8x |

`direct` memorised its training years: up to +0.6 Sharpe over equal weights
there, down to -0.3 after them. `steady` fixed that and landed on equal weights.

## Holdout, 2022-12-29 to 2026-12-23

The five dashboard stocks, $100,000. `steady`, risk 1 was chosen and committed
before this was run, once.

| Strategy | Final value | Sharpe | Worst fall |
|---|---|---|---|
| `steady`, risk 1 | $399,711 | 1.53 | -26.3% |
| Live model, `ppo_policy_100k` | $427,857 | 1.56 | -26.4% |
| Equal weights, monthly | $392,725 | 1.52 | -26.6% |
| Buy and hold | $418,091 | 1.30 | -34.5% |

This period has now been seen. A later attempt needs days after 2026-12-23, or
inputs other than daily closes, for its test to mean anything.
