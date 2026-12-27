# The market without a shock, and other routing rules

Development seeds. Medians over seeds with 95 per cent bootstrap intervals, and means where the text says so.

## EUR/USD, 100 seeds

Capital that leaves the pool without a shock, per cent of the reserves at the opening (a negative value is an inflow)

| Window | No shock | Fall of 1.2 % | Fall of 5.0 % | Fall of 14.4 % |
|---|---|---|---|---|
| 150 s | 1.2 [-0.5, 2.3] | 43.4 [30.1, 43.7] | 43.2 [30.0, 43.5] | 42.5 [29.6, 42.9] |
| 600 s | 17.2 [8.7, 22.0] | 99.9 [89.7, 99.9] | 93.4 [84.9, 99.5] | 97.9 [97.9, 98.0] |
| 1800 s | 20.7 [15.5, 28.1] | 99.9 [56.4, 99.9] | 42.8 [-31.7, 99.5] | 97.9 [97.9, 98.0] |

Result of the capital in 1,800 seconds without a shock

| Design | Result, quote units | Basis points of capital a year, median | The same, mean | Seeds with a gain, per cent |
|---|---|---|---|---|
| pool | 1.60 [1.48, 1.71] | 204 [188, 218] | 217 [204, 231] | 100 |
| quoter | 0.91 [0.71, 1.10] | 116 [92, 140] | 125 [109, 141] | 99 |
| ladder | 0.76 [0.64, 0.88] | 97 [81, 112] | 103 [91, 117] | 98 |

The pool under other routing rules. The crisis share is the share of time in a fall that calm earnings can pay for, with a cost of capital of zero and with the calm return and the crisis loss at their medians.

| Routing | Pool share of customer volume, calm | Calm result, bps a year, median | Calm result, bps a year, mean | Gain from customers, units | Loss to arbitrage after its fees, units | Leaves in 1,800 s, % | Loss in 150 s after 1.2 %, units | After 14.4 % | Crisis share at 1.2 %, per million |
|---|---|---|---|---|---|---|---|---|---|
| Calibrated routing | 16.8 [16.2, 18.3] | 204 [190, 218] | 217 [204, 231] | 1.65 [1.53, 1.80] | 0.05 [0.03, 0.09] | 20.7 [15.1, 28.0] | 545 [535, 560] | 12,229 [11,903, 12,489] | 244 |
| No noise in the perceived cost | 11.8 [10.9, 12.7] | 131 [124, 140] | 135 [126, 144] | 1.04 [0.98, 1.13] | 0.01 [0.00, 0.02] | 38.1 [34.6, 41.5] | 537 [522, 550] | 11,518 [11,197, 11,973] | 159 |
| Always the cheaper venue | 0.0 [0.0, 0.0] | 0 [-0, 0] | 0 [0, 0] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.0 [100.0, 100.0] | 335 [306, 367] | 9,002 [8,328, 9,340] | 0 |
| Fixed share of 22 per cent (placebo) | 22.2 [20.8, 24.6] | 371 [325, 417] | 402 [371, 432] | 5.26 [4.46, 6.84] | 2.41 [1.93, 3.10] | 23.3 [15.1, 27.0] | 576 [560, 611] | 12,038 [11,466, 12,514] | 421 |
| Fixed share of 50 per cent | 50.0 [47.0, 52.3] | 809 [746, 871] | 830 [783, 880] | 9.58 [8.89, 10.67] | 3.17 [2.84, 3.45] | -14.6 [-16.7, -11.8] | 656 [648, 674] | 14,255 [13,757, 14,626] | 803 |
| Slow return of the latent price | 16.1 [15.2, 17.5] | 162 [143, 185] | 174 [159, 190] | 1.48 [1.28, 1.69] | 0.22 [0.18, 0.27] | 35.2 [30.6, 38.4] | 536 [520, 551] | 11,549 [11,162, 11,766] | 197 |
| Cheaper venue and slow return | 0.2 [0.1, 0.3] | -0 [-0, 0] | -0 [-1, -0] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 100.0 [100.0, 100.0] | 334 [300, 361] | 8,862 [7,979, 9,616] | 0 |

## EUR/CHF, 100 seeds

Capital that leaves the pool without a shock, per cent of the reserves at the opening (a negative value is an inflow)

| Window | No shock | Fall of 1.2 % | Fall of 5.0 % | Fall of 14.4 % |
|---|---|---|---|---|
| 150 s | -23.3 [-23.9, -22.3] | 30.1 [30.1, 30.1] | 30.0 [30.0, 30.0] | 29.7 [29.7, 29.7] |
| 600 s | -29.1 [-31.0, -27.9] | 99.9 [99.9, 99.9] | 94.2 [88.5, 99.6] | 98.4 [98.4, 98.4] |
| 1800 s | -29.1 [-31.2, -27.5] | 99.9 [99.9, 99.9] | 83.9 [31.9, 99.6] | 98.4 [98.4, 98.4] |

Result of the capital in 1,800 seconds without a shock

| Design | Result, quote units | Basis points of capital a year, median | The same, mean | Seeds with a gain, per cent |
|---|---|---|---|---|
| pool | 2.31 [2.05, 2.53] | 293 [258, 321] | 306 [288, 326] | 100 |
| quoter | 1.48 [1.09, 1.74] | 188 [135, 221] | 206 [179, 233] | 99 |
| ladder | 1.16 [0.89, 1.43] | 147 [113, 179] | 173 [149, 199] | 98 |

The pool under other routing rules. The crisis share is the share of time in a fall that calm earnings can pay for, with a cost of capital of zero and with the calm return and the crisis loss at their medians.

| Routing | Pool share of customer volume, calm | Calm result, bps a year, median | Calm result, bps a year, mean | Gain from customers, units | Loss to arbitrage after its fees, units | Leaves in 1,800 s, % | Loss in 150 s after 1.2 %, units | After 14.4 % | Crisis share at 1.2 %, per million |
|---|---|---|---|---|---|---|---|---|---|
| Calibrated routing | 23.2 [21.6, 24.6] | 293 [258, 321] | 306 [288, 326] | 2.70 [2.20, 3.09] | 0.29 [0.18, 0.40] | -29.1 [-31.2, -27.5] | 418 [411, 425] | 10,990 [10,845, 11,159] | 458 |
| No noise in the perceived cost | 17.2 [16.0, 17.9] | 202 [187, 220] | 217 [203, 232] | 1.64 [1.51, 1.97] | 0.02 [0.00, 0.17] | -32.0 [-32.8, -31.1] | 409 [405, 415] | 10,771 [10,667, 10,872] | 323 |
| Always the cheaper venue | 2.0 [1.5, 2.6] | 23 [16, 27] | 27 [23, 32] | 0.18 [0.12, 0.22] | 0.00 [0.00, 0.00] | -27.3 [-28.2, -25.0] | 381 [379, 383] | 10,159 [10,101, 10,209] | 39 |
| Fixed share of 22 per cent (placebo) | 22.0 [20.7, 23.3] | 343 [324, 375] | 360 [335, 387] | 3.64 [3.23, 4.18] | 0.92 [0.73, 1.28] | -26.9 [-29.6, -23.1] | 469 [459, 538] | 11,038 [10,853, 11,423] | 478 |
| Fixed share of 50 per cent | 49.3 [47.0, 50.5] | 789 [738, 830] | 802 [764, 839] | 8.62 [7.96, 9.15] | 2.41 [2.19, 2.66] | -16.7 [-16.7, -16.7] | 460 [456, 465] | 11,818 [11,686, 11,913] | 1117 |
| Slow return of the latent price | 23.4 [21.6, 24.4] | 283 [257, 308] | 303 [284, 323] | 2.65 [2.35, 3.14] | 0.43 [0.29, 0.70] | -29.6 [-30.9, -28.0] | 418 [413, 430] | 11,028 [10,918, 11,138] | 441 |
| Cheaper venue and slow return | 3.2 [2.4, 3.7] | 15 [9, 22] | 24 [18, 29] | 0.12 [0.07, 0.17] | 0.00 [0.00, 0.00] | 26.1 [-22.4, 66.2] | 382 [378, 384] | 10,133 [10,050, 10,174] | 26 |

