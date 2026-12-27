# Calm mean quoted spread when one parameter moves

Development seeds 42 to 73, no shock, 1,000 periods. Medians over 32 seeds in basis points with 95 per cent bootstrap intervals. Each parameter is halved and doubled, the two counts move by one. \* the interval does not meet that of the baseline, x outside the acceptance band.

## EUR/USD

Baseline 0.868 [0.862, 0.883], acceptance band [0.51, 1.11]. 1 of 20 moves leave the band, 13 move the spread beyond the intervals.

| Parameter | Calibrated | Lower | Higher |
|---|---|---|---|
| Latent price volatility | 0.0012859 | 0.715 [0.707, 0.722] \* | 1.115 [1.073, 1.141] \* x |
| Non-bank providers, count | 2 | 0.984 [0.951, 1.026] \* | 0.807 [0.793, 0.820] \* |
| Non-bank volatility loading | 2 | 0.707 [0.697, 0.724] \* | 1.028 [0.998, 1.043] \* |
| Quoting increment | 0.000909 | 0.807 [0.787, 0.819] \* | 0.930 [0.913, 0.937] \* |
| Dealer staleness tolerance | 0.06 | 0.821 [0.799, 0.848] \* | 0.915 [0.900, 0.923] \* |
| Non-bank absence rate | 0 | no move, value is zero | no move, value is zero |
| Non-bank quote constant | 0.3 | 0.764 [0.755, 0.782] \* | 0.987 [0.975, 1.018] \* |
| Dealer depth constant | 120 | 0.828 [0.809, 0.845] \* | 0.872 [0.856, 0.884] |
| Dealers, count | 5 | 0.870 [0.861, 0.885] | 0.844 [0.833, 0.867] |
| Dealer volatility loading | 0.5 | 0.860 [0.848, 0.870] | 0.863 [0.853, 0.869] |
| Dealer quote constant | 0.05 | 0.852 [0.843, 0.873] | 0.866 [0.857, 0.889] |

## EUR/CHF

Baseline 0.924 [0.863, 1.007], acceptance band [0.80, 1.10]. 2 of 22 moves leave the band, 4 move the spread beyond the intervals.

| Parameter | Calibrated | Lower | Higher |
|---|---|---|---|
| Latent price volatility | 0.0007201 | 0.895 [0.831, 0.942] | 1.086 [1.066, 1.126] \* |
| Non-bank providers, count | 1 | 1.297 [1.177, 1.377] \* x | 0.807 [0.788, 0.823] \* |
| Non-bank volatility loading | 2 | 0.886 [0.840, 0.923] | 1.008 [0.948, 1.058] |
| Quoting increment | 0.0008326 | 0.875 [0.808, 0.947] | 1.042 [0.997, 1.085] |
| Dealer staleness tolerance | 0.06 | 0.868 [0.822, 0.929] | 1.032 [0.995, 1.061] |
| Non-bank absence rate | 0.65 | 0.881 [0.866, 0.901] | 1.131 [1.026, 1.203] \* x |
| Non-bank quote constant | 0.3 | 0.860 [0.829, 0.909] | 1.036 [1.007, 1.106] |
| Dealer depth constant | 120 | 0.984 [0.912, 1.053] | 0.909 [0.875, 0.969] |
| Dealers, count | 5 | 1.004 [0.971, 1.041] | 0.926 [0.858, 0.960] |
| Dealer volatility loading | 0.5 | 0.930 [0.895, 0.963] | 0.965 [0.907, 1.015] |
| Dealer quote constant | 0.05 | 0.917 [0.893, 0.926] | 0.949 [0.918, 1.029] |

