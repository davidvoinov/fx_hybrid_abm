# The price at which the quoter and the ladder quote

The round trip price of both order book arms runs from half to eight times the matched price (2.3212 bp on EUR/USD, 2.3019 bp on EUR/CHF). The pool, the capital, the display and the market stay as in the base case. Seeds 42 to 141. Main reading: seconds in which both markets quote. Charged reading: a second without a quote costs the highest round trip of its seed. A design is named cheaper only when both readings agree with the whole 95 per cent interval on one side of 1. No saving means that the design makes these trades dearer than the market without a facility, so its loss buys nothing for them.

## Who is cheaper, by price

| Pair | Against | Seconds | Units | Fall | x0.5 | x0.75 | x1 | x1.5 | x2 | x4 | x8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EUR/USD | ladder | 150 | 2 | 1.2 | ladder | ladder | open | pool | pool | no saving | open |
| EUR/USD | ladder | 150 | 2 | 14.4 | pool | pool | pool | pool | pool | pool | open |
| EUR/USD | ladder | 150 | 20 | 1.2 | ladder | ladder | ladder | ladder | ladder | ladder | ladder |
| EUR/USD | ladder | 150 | 20 | 14.4 | open | open | open | open | open | open | open |
| EUR/USD | ladder | 600 | 2 | 1.2 | ladder | ladder | ladder | open | pool | no saving | pool |
| EUR/USD | ladder | 600 | 2 | 14.4 | ladder | ladder | open | open | open | open | open |
| EUR/USD | ladder | 600 | 20 | 1.2 | ladder | ladder | ladder | ladder | ladder | ladder | ladder |
| EUR/USD | ladder | 600 | 20 | 14.4 | open | open | open | open | open | open | open |
| EUR/USD | quoter | 150 | 2 | 1.2 | pool | pool | pool | pool | pool | open | no saving |
| EUR/USD | quoter | 150 | 2 | 14.4 | pool | pool | pool | pool | pool | pool | pool |
| EUR/USD | quoter | 150 | 20 | 1.2 | pool | pool | open | quoter | quoter | quoter | quoter |
| EUR/USD | quoter | 150 | 20 | 14.4 | pool | pool | pool | pool | pool | open | open |
| EUR/USD | quoter | 600 | 2 | 1.2 | pool | pool | quoter | pool | pool | open | open |
| EUR/USD | quoter | 600 | 2 | 14.4 | quoter | quoter | open | open | open | open | open |
| EUR/USD | quoter | 600 | 20 | 1.2 | open | quoter | quoter | quoter | quoter | quoter | quoter |
| EUR/USD | quoter | 600 | 20 | 14.4 | pool | pool | pool | pool | pool | open | open |
| EUR/CHF | ladder | 150 | 2 | 1.2 | pool | pool | pool | pool | pool | pool | open |
| EUR/CHF | ladder | 150 | 2 | 14.4 | pool | pool | pool | pool | open | ladder | pool |
| EUR/CHF | ladder | 150 | 20 | 1.2 | ladder | ladder | ladder | ladder | ladder | ladder | ladder |
| EUR/CHF | ladder | 150 | 20 | 14.4 | pool | open | open | open | open | ladder | open |
| EUR/CHF | ladder | 600 | 2 | 1.2 | ladder | ladder | ladder | pool | pool | no saving | open |
| EUR/CHF | ladder | 600 | 2 | 14.4 | ladder | ladder | ladder | ladder | ladder | ladder | ladder |
| EUR/CHF | ladder | 600 | 20 | 1.2 | ladder | ladder | ladder | ladder | ladder | open | ladder |
| EUR/CHF | ladder | 600 | 20 | 14.4 | ladder | ladder | ladder | ladder | ladder | ladder | ladder |
| EUR/CHF | quoter | 150 | 2 | 1.2 | pool | pool | pool | pool | pool | pool | open |
| EUR/CHF | quoter | 150 | 2 | 14.4 | pool | pool | pool | pool | pool | pool | pool |
| EUR/CHF | quoter | 150 | 20 | 1.2 | open | pool | open | quoter | quoter | quoter | quoter |
| EUR/CHF | quoter | 150 | 20 | 14.4 | pool | pool | pool | pool | pool | pool | open |
| EUR/CHF | quoter | 600 | 2 | 1.2 | pool | pool | pool | pool | pool | open | open |
| EUR/CHF | quoter | 600 | 2 | 14.4 | quoter | quoter | quoter | quoter | quoter | quoter | quoter |
| EUR/CHF | quoter | 600 | 20 | 1.2 | no saving | open | quoter | quoter | quoter | open | quoter |
| EUR/CHF | quoter | 600 | 20 | 14.4 | quoter | quoter | quoter | quoter | quoter | quoter | quoter |

Rankings that turn against the matched price (both sides named):

- EUR/CHF, 14.4 per cent, 150 s, 2 units, against the ladder: pool at x1, ladder at x4
- EUR/CHF, 1.2 per cent, 600 s, 2 units, against the ladder: ladder at x1, pool at x1.5
- EUR/CHF, 1.2 per cent, 600 s, 2 units, against the ladder: ladder at x1, pool at x2
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the ladder: ladder at x1, pool at x2
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the ladder: ladder at x1, pool at x8
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the quoter: quoter at x1, pool at x0.5
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the quoter: quoter at x1, pool at x0.75
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the quoter: quoter at x1, pool at x1.5
- EUR/USD, 1.2 per cent, 600 s, 2 units, against the quoter: quoter at x1, pool at x2

## EUR/USD, fall of 1.2 per cent, first 150 seconds, 100 seeds

Pool: loss 545, saving 2.80 bp on 2 units and 7.36 on 20 (charged 2.80 and 7.58), peak 2.6 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 1.10 [1.06, 1.15] | 1.10 [1.06, 1.15] | ladder | 1.28 [1.12, 1.32] | 1.24 [1.11, 1.30] | ladder | 600 | 3.39 / 3.39 | 10.38 / 10.38 | 2.9 |
| 1.74 (x0.75) | 1.08 [1.06, 1.12] | 1.08 [1.05, 1.12] | ladder | 1.32 [1.15, 1.36] | 1.28 [1.15, 1.35] | ladder | 568 | 3.16 / 3.16 | 10.13 / 10.13 | 3.1 |
| 2.32 (x1) | 1.03 [1.00, 1.07] | 1.03 [1.00, 1.07] | open | 1.34 [1.16, 1.38] | 1.30 [1.15, 1.35] | ladder | 550 | 2.92 / 2.92 | 9.91 / 9.91 | 3.4 |
| 3.48 (x1.5) | 0.95 [0.91, 0.99] | 0.95 [0.91, 0.99] | pool | 1.38 [1.21, 1.43] | 1.34 [1.20, 1.41] | ladder | 504 | 2.46 / 2.46 | 9.38 / 9.38 | 4.0 |
| 4.64 (x2) | 0.78 [0.74, 0.82] | 0.78 [0.74, 0.82] | pool | 1.37 [1.19, 1.42] | 1.33 [1.19, 1.40] | ladder | 477 | 1.91 / 1.91 | 8.82 / 8.82 | 5.1 |
| 9.28 (x4) | n/a | n/a | no saving | 1.39 [1.19, 1.47] | 1.35 [1.20, 1.45] | ladder | 351 | -0.30 / -0.30 | 6.59 / 6.57 | 9.8 |
| 18.57 (x8) | n/a | n/a | open | 2.08 [1.60, 2.40] | 2.01 [1.60, 2.37] | ladder | 159 | -0.11 / -0.11 | 4.46 / 4.46 | 19.0 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 0.35 [0.32, 0.37] | 0.34 [0.32, 0.36] | pool | 0.20 [0.13, 0.26] | 0.19 [0.13, 0.25] | pool | 1,089 | 1.93 / 1.92 | 2.96 / 2.91 | 20.2 |
| 1.74 (x0.75) | 0.54 [0.52, 0.57] | 0.54 [0.52, 0.56] | pool | 0.60 [0.51, 0.66] | 0.56 [0.47, 0.63] | pool | 920 | 2.57 / 2.53 | 7.45 / 7.18 | 17.3 |
| 2.32 (x1) | 0.85 [0.82, 0.88] | 0.85 [0.82, 0.88] | pool | 1.12 [0.99, 1.16] | 1.08 [0.98, 1.14] | open | 650 | 2.84 / 2.84 | 9.79 / 9.79 | 9.9 |
| 3.48 (x1.5) | 0.82 [0.78, 0.87] | 0.82 [0.78, 0.87] | pool | 1.22 [1.07, 1.29] | 1.19 [1.05, 1.27] | quoter | 576 | 2.41 / 2.41 | 9.52 / 9.52 | 4.6 |
| 4.64 (x2) | 0.73 [0.69, 0.78] | 0.73 [0.68, 0.78] | pool | 1.27 [1.10, 1.33] | 1.23 [1.09, 1.32] | quoter | 526 | 1.96 / 1.96 | 9.02 / 9.02 | 4.7 |
| 9.28 (x4) | 0.01 (unstable) | 0.01 (unstable) | open | 1.41 [1.21, 1.48] | 1.37 [1.20, 1.47] | quoter | 366 | 0.02 / 0.02 | 6.97 / 6.97 | 9.4 |
| 18.57 (x8) | n/a | n/a | no saving | 1.89 [1.58, 2.29] | 1.83 [1.58, 2.25] | quoter | 169 | -0.29 / -0.29 | 4.30 / 4.30 | 18.8 |

## EUR/USD, fall of 14.4 per cent, first 150 seconds, 100 seeds

Pool: loss 12,229, saving 5.60 bp on 2 units and 61.97 on 20 (charged 6.36 and 378.53), peak 2.7 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 0.43 [0.38, 0.47] | 0.52 [0.47, 0.62] | pool | 0.79 [0.63, 0.88] | 1.00 [0.95, 1.21] | open | 12,185 | 2.39 / 3.28 | 48.70 / 375.52 | 228.6 |
| 1.74 (x0.75) | 0.40 [0.31, 0.44] | 0.48 [0.44, 0.57] | pool | 0.82 [0.62, 0.89] | 1.04 [0.99, 1.25] | open | 11,848 | 2.15 / 2.93 | 49.51 / 382.03 | 236.2 |
| 2.32 (x1) | 0.37 [0.30, 0.43] | 0.48 [0.42, 0.53] | pool | 0.84 [0.61, 0.91] | 1.06 [1.00, 1.28] | open | 11,605 | 1.95 / 2.87 | 49.42 / 379.44 | 233.5 |
| 3.48 (x1.5) | 0.35 [0.28, 0.41] | 0.41 [0.37, 0.53] | pool | 0.85 [0.58, 0.95] | 1.09 [1.03, 1.30] | open | 11,330 | 1.82 / 2.42 | 48.77 / 381.46 | 224.3 |
| 4.64 (x2) | 0.20 [0.14, 0.25] | 0.34 [0.29, 0.45] | pool | 0.86 [0.58, 0.94] | 1.10 [1.05, 1.35] | open | 11,288 | 1.02 / 1.98 | 49.21 / 385.90 | 258.2 |
| 9.28 (x4) | 0.07 [0.03, 0.13] | 0.27 [0.17, 0.38] | pool | 0.90 [0.62, 1.00] | 1.21 [1.15, 1.46] | open | 10,155 | 0.31 / 1.44 | 46.55 / 381.36 | 265.7 |
| 18.57 (x8) | n/a | 0.18 [0.08, 0.31] | open | 0.94 [0.63, 1.07] | 1.34 [1.27, 1.59] | open | 9,181 | -0.09 / 0.85 | 43.56 / 381.61 | 307.2 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 0.40 [0.34, 0.49] | 0.52 [0.44, 0.58] | pool | 0.81 [0.50, 0.87] | 0.24 [0.21, 0.30] | pool | 12,334 | 2.27 / 3.36 | 50.82 / 92.62 | 244.4 |
| 1.74 (x0.75) | 0.38 [0.30, 0.46] | 0.51 [0.44, 0.56] | pool | 0.81 [0.64, 0.87] | 0.24 [0.22, 0.30] | pool | 12,308 | 2.14 / 3.26 | 50.28 / 93.09 | 202.0 |
| 2.32 (x1) | 0.36 [0.32, 0.42] | 0.41 [0.34, 0.52] | pool | 0.83 [0.53, 0.88] | 0.25 [0.21, 0.30] | pool | 12,196 | 2.03 / 2.58 | 51.11 / 92.86 | 209.2 |
| 3.48 (x1.5) | 0.35 [0.30, 0.40] | 0.41 [0.36, 0.52] | pool | 0.84 [0.53, 0.90] | 0.25 [0.21, 0.32] | pool | 11,958 | 1.89 / 2.52 | 50.71 / 91.62 | 212.9 |
| 4.64 (x2) | 0.27 [0.22, 0.32] | 0.38 [0.33, 0.44] | pool | 0.86 [0.61, 0.92] | 0.27 [0.23, 0.33] | pool | 11,724 | 1.43 / 2.31 | 50.98 / 97.43 | 219.2 |
| 9.28 (x4) | 0.18 [0.11, 0.23] | 0.36 [0.24, 0.46] | pool | 0.91 [0.60, 0.98] | 1.01 [0.88, 1.26] | open | 10,909 | 0.89 / 2.06 | 50.29 / 339.71 | 265.4 |
| 18.57 (x8) | 0.13 [0.06, 0.23] | 0.30 [0.25, 0.41] | pool | 0.89 [0.58, 1.02] | 1.22 [1.15, 1.51] | open | 9,934 | 0.60 / 1.55 | 44.93 / 374.22 | 230.5 |

## EUR/USD, fall of 1.2 per cent, first 600 seconds, 100 seeds

Pool: loss 544, saving 0.90 bp on 2 units and 2.04 on 20 (charged 0.90 and 2.18), peak 7.1 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 1.74 [1.57, 1.89] | 1.74 [1.58, 1.87] | ladder | 3.20 [2.30, 4.33] | 3.07 [2.37, 4.56] | ladder | 597 | 1.72 / 1.72 | 7.19 / 7.37 | 3.0 |
| 1.74 (x0.75) | 1.57 [1.42, 1.70] | 1.57 [1.43, 1.69] | ladder | 3.31 [2.37, 4.57] | 3.16 [2.48, 4.62] | ladder | 564 | 1.46 / 1.46 | 7.00 / 7.15 | 3.2 |
| 2.32 (x1) | 1.38 [1.24, 1.48] | 1.38 [1.24, 1.47] | ladder | 3.31 [2.37, 4.50] | 3.16 [2.46, 4.67] | ladder | 546 | 1.24 / 1.24 | 6.77 / 6.92 | 3.6 |
| 3.48 (x1.5) | 1.06 [0.92, 1.18] | 1.06 [0.92, 1.19] | open | 3.35 [2.43, 4.62] | 3.19 [2.51, 4.68] | ladder | 503 | 0.88 / 0.88 | 6.32 / 6.45 | 4.4 |
| 4.64 (x2) | 0.58 [0.45, 0.70] | 0.58 [0.45, 0.69] | pool | 3.27 [2.36, 4.46] | 3.14 [2.48, 4.54] | ladder | 470 | 0.45 / 0.45 | 5.77 / 5.93 | 5.7 |
| 9.28 (x4) | n/a | n/a | no saving | 3.45 [2.51, 4.69] | 3.23 [2.55, 4.73] | ladder | 339 | -0.56 / -0.56 | 4.39 / 4.39 | 9.8 |
| 18.57 (x8) | 0.46 [0.06, 0.96] | 0.46 [0.07, 0.97] | pool | 5.74 [3.60, 7.86] | 5.65 [3.96, 8.32] | ladder | 159 | 0.12 / 0.12 | 3.43 / 3.61 | 19.0 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 0.76 [0.67, 0.81] | 0.75 [0.68, 0.79] | pool | 0.81 [0.58, 1.11] | 0.79 [0.61, 1.15] | open | 1,088 | 1.36 / 1.35 | 3.29 / 3.44 | 20.2 |
| 1.74 (x0.75) | 0.84 [0.77, 0.92] | 0.84 [0.77, 0.91] | pool | 1.68 [1.15, 2.26] | 1.50 [1.13, 2.21] | quoter | 919 | 1.28 / 1.28 | 5.81 / 5.54 | 17.3 |
| 2.32 (x1) | 1.12 [1.00, 1.20] | 1.13 [1.01, 1.21] | quoter | 2.85 [2.06, 3.86] | 2.73 [2.12, 4.01] | quoter | 649 | 1.20 / 1.20 | 6.94 / 7.11 | 10.3 |
| 3.48 (x1.5) | 0.86 [0.78, 1.00] | 0.87 [0.78, 0.99] | pool | 3.00 [2.15, 4.09] | 2.89 [2.23, 4.20] | quoter | 570 | 0.81 / 0.81 | 6.42 / 6.60 | 5.8 |
| 4.64 (x2) | 0.54 [0.40, 0.70] | 0.56 [0.40, 0.69] | pool | 3.07 [2.19, 4.11] | 2.95 [2.26, 4.21] | quoter | 515 | 0.46 / 0.48 | 5.93 / 6.08 | 4.7 |
| 9.28 (x4) | n/a | n/a | open | 3.51 [2.52, 4.69] | 3.33 [2.66, 4.87] | quoter | 359 | -0.08 / -0.08 | 4.72 / 4.80 | 9.4 |
| 18.57 (x8) | 0.05 (unstable) | 0.05 (unstable) | open | 4.62 [3.16, 6.37] | 5.04 [3.61, 6.98] | quoter | 165 | 0.01 / 0.01 | 2.86 / 3.33 | 18.8 |

## EUR/USD, fall of 14.4 per cent, first 600 seconds, 100 seeds

Pool: loss 12,226, saving 2.33 bp on 2 units and 61.97 on 20 (charged 15.31 and 241.96), peak 54.5 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 1.18 [1.11, 1.32] | 2.18 [1.66, 3.36] | ladder | 0.79 [0.64, 0.88] | 1.70 [1.59, 2.30] | open | 12,191 | 2.74 / 33.27 | 48.70 / 409.21 | 228.6 |
| 1.74 (x0.75) | 1.10 [1.01, 1.23] | 2.21 [1.70, 3.40] | ladder | 0.82 [0.62, 0.89] | 1.80 [1.67, 2.42] | open | 11,845 | 2.47 / 32.78 | 49.51 / 421.92 | 236.2 |
| 2.32 (x1) | 1.01 [0.92, 1.12] | 2.31 [1.75, 3.46] | open | 0.84 [0.61, 0.91] | 1.79 [1.68, 2.43] | open | 11,602 | 2.23 / 33.62 | 49.42 / 411.06 | 233.5 |
| 3.48 (x1.5) | 0.90 [0.78, 0.99] | 2.12 [1.62, 3.12] | open | 0.85 [0.59, 0.95] | 1.83 [1.72, 2.47] | open | 11,328 | 1.95 / 30.03 | 48.77 / 409.95 | 224.3 |
| 4.64 (x2) | 0.71 [0.63, 0.79] | 2.46 [1.83, 3.59] | open | 0.86 [0.60, 0.94] | 1.88 [1.74, 2.55] | open | 11,285 | 1.53 / 34.83 | 49.21 / 419.32 | 258.2 |
| 9.28 (x4) | 0.47 [0.38, 0.58] | 2.79 [2.13, 4.10] | open | 0.90 [0.63, 1.00] | 2.05 [1.89, 2.75] | open | 10,153 | 0.92 / 35.48 | 46.55 / 411.68 | 265.7 |
| 18.57 (x8) | 0.20 [0.12, 0.30] | 2.99 [2.22, 4.28] | open | 0.94 [0.65, 1.07] | 2.26 [2.10, 3.03] | open | 9,171 | 0.35 / 34.32 | 43.56 / 409.72 | 307.2 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.16 (x0.5) | 1.20 [1.05, 1.30] | 2.46 [1.86, 3.70] | quoter | 0.81 [0.51, 0.87] | 0.09 [0.08, 0.13] | pool | 12,333 | 2.82 / 38.03 | 50.82 / 23.15 | 250.7 |
| 1.74 (x0.75) | 1.09 [1.01, 1.19] | 2.16 [1.65, 3.12] | quoter | 0.81 [0.64, 0.87] | 0.10 [0.08, 0.13] | pool | 12,308 | 2.56 / 33.26 | 50.28 / 23.27 | 202.0 |
| 2.32 (x1) | 1.01 [0.89, 1.10] | 2.18 [1.64, 3.22] | open | 0.83 [0.54, 0.88] | 0.10 [0.08, 0.13] | pool | 12,194 | 2.34 / 33.26 | 51.11 / 23.13 | 209.2 |
| 3.48 (x1.5) | 0.85 [0.75, 0.96] | 2.24 [1.68, 3.29] | open | 0.84 [0.53, 0.90] | 0.10 [0.08, 0.14] | pool | 11,957 | 1.93 / 33.49 | 50.71 / 22.91 | 212.9 |
| 4.64 (x2) | 0.77 [0.63, 0.86] | 2.21 [1.72, 3.29] | open | 0.86 [0.63, 0.92] | 0.10 [0.09, 0.15] | pool | 11,723 | 1.72 / 32.49 | 50.98 / 24.36 | 219.2 |
| 9.28 (x4) | 0.56 [0.44, 0.65] | 2.40 [1.84, 3.58] | open | 0.91 [0.61, 0.98] | 1.05 [0.72, 1.85] | open | 10,906 | 1.17 / 32.73 | 50.29 / 227.26 | 265.4 |
| 18.57 (x8) | 0.27 [0.17, 0.41] | 2.51 [2.02, 3.78] | open | 0.89 [0.59, 1.02] | 1.95 [1.74, 2.71] | open | 9,929 | 0.51 / 31.26 | 44.93 / 383.62 | 230.5 |

## EUR/CHF, fall of 1.2 per cent, first 150 seconds, 100 seeds

Pool: loss 418, saving 3.73 bp on 2 units and 4.27 on 20 (charged 3.80 and 4.85), peak 2.5 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 0.93 [0.90, 0.95] | 0.93 [0.90, 0.95] | pool | 1.21 [1.14, 1.24] | 1.15 [1.11, 1.19] | ladder | 507 | 4.20 / 4.28 | 6.27 / 6.80 | 2.8 |
| 1.73 (x0.75) | 0.96 [0.93, 0.99] | 0.96 [0.93, 0.99] | pool | 1.27 [1.20, 1.31] | 1.21 [1.16, 1.26] | ladder | 466 | 3.97 / 4.06 | 6.04 / 6.56 | 3.0 |
| 2.30 (x1) | 0.93 [0.89, 0.96] | 0.93 [0.90, 0.96] | pool | 1.25 [1.17, 1.29] | 1.20 [1.14, 1.25] | ladder | 453 | 3.75 / 3.84 | 5.79 / 6.32 | 3.3 |
| 3.45 (x1.5) | 0.94 [0.89, 0.96] | 0.95 [0.89, 0.96] | pool | 1.31 [1.23, 1.35] | 1.27 [1.19, 1.30] | ladder | 397 | 3.31 / 3.41 | 5.31 / 5.83 | 3.9 |
| 4.60 (x2) | 0.83 [0.78, 0.86] | 0.83 [0.79, 0.86] | pool | 1.24 [1.17, 1.29] | 1.21 [1.14, 1.26] | ladder | 376 | 2.79 / 2.84 | 4.79 / 5.26 | 4.9 |
| 9.21 (x4) | 0.37 [0.30, 0.47] | 0.40 [0.34, 0.51] | pool | 1.19 [1.06, 1.28] | 1.16 [1.10, 1.32] | ladder | 240 | 0.79 / 0.86 | 2.93 / 3.22 | 9.4 |
| 18.42 (x8) | 1.16 [0.72, 1.74] | 1.27 [0.77, 1.85] | open | 2.86 [2.22, 4.14] | 2.96 [2.44, 4.17] | ladder | 66 | 0.68 / 0.76 | 1.93 / 2.26 | 18.6 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 0.29 [0.28, 0.30] | 0.29 [0.28, 0.30] | pool | 0.01 (unstable) | 0.04 [0.01, 0.07] | open | 1,058 | 2.71 / 2.77 | 0.08 / 0.46 | 19.2 |
| 1.73 (x0.75) | 0.45 [0.44, 0.47] | 0.46 [0.44, 0.47] | pool | 0.57 [0.52, 0.60] | 0.53 [0.48, 0.58] | pool | 819 | 3.30 / 3.42 | 4.78 / 5.02 | 16.9 |
| 2.30 (x1) | 0.72 [0.68, 0.76] | 0.73 [0.69, 0.76] | pool | 1.01 [0.93, 1.04] | 0.97 [0.90, 1.01] | open | 563 | 3.60 / 3.76 | 5.81 / 6.31 | 10.2 |
| 3.45 (x1.5) | 0.80 [0.73, 0.83] | 0.80 [0.74, 0.84] | pool | 1.14 [1.04, 1.19] | 1.09 [1.01, 1.15] | quoter | 461 | 3.28 / 3.34 | 5.38 / 5.85 | 5.7 |
| 4.60 (x2) | 0.80 [0.75, 0.86] | 0.80 [0.75, 0.86] | pool | 1.20 [1.11, 1.28] | 1.14 [1.08, 1.24] | quoter | 404 | 2.87 / 2.94 | 4.94 / 5.36 | 4.7 |
| 9.21 (x4) | 0.70 [0.55, 0.81] | 0.69 [0.57, 0.83] | pool | 1.30 [1.18, 1.40] | 1.26 [1.17, 1.39] | quoter | 251 | 1.56 / 1.58 | 3.34 / 3.68 | 9.4 |
| 18.42 (x8) | 1.64 [0.93, 2.31] | 1.71 [1.08, 2.40] | open | 3.56 [2.35, 4.72] | 3.75 [2.51, 4.90] | quoter | 53 | 0.77 / 0.82 | 1.92 / 2.30 | 18.6 |

## EUR/CHF, fall of 14.4 per cent, first 150 seconds, 100 seeds

Pool: loss 10,990, saving 9.23 bp on 2 units and 11.96 on 20 (charged 9.23 and 12.04), peak 2.7 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 0.89 [0.84, 0.92] | 0.89 [0.84, 0.92] | pool | 0.94 [0.91, 0.98] | 0.94 [0.90, 0.98] | pool | 10,214 | 7.63 / 7.63 | 10.46 / 10.49 | 41.0 |
| 1.73 (x0.75) | 0.91 [0.87, 0.94] | 0.91 [0.86, 0.94] | pool | 0.97 [0.93, 1.02] | 0.97 [0.92, 1.02] | open | 9,947 | 7.59 / 7.59 | 10.49 / 10.60 | 40.4 |
| 2.30 (x1) | 0.91 [0.88, 0.95] | 0.92 [0.88, 0.95] | pool | 0.98 [0.96, 1.03] | 0.97 [0.95, 1.03] | open | 9,847 | 7.52 / 7.58 | 10.50 / 10.48 | 39.4 |
| 3.45 (x1.5) | 0.96 [0.92, 0.99] | 0.97 [0.92, 0.99] | pool | 1.03 [0.98, 1.07] | 1.03 [0.98, 1.08] | open | 9,371 | 7.52 / 7.60 | 10.51 / 10.55 | 39.1 |
| 4.60 (x2) | 0.98 [0.93, 1.00] | 0.98 [0.93, 1.00] | open | 1.04 [1.00, 1.08] | 1.04 [0.99, 1.08] | open | 9,197 | 7.54 / 7.54 | 10.41 / 10.45 | 39.3 |
| 9.21 (x4) | 1.12 [1.06, 1.16] | 1.12 [1.06, 1.16] | ladder | 1.18 [1.14, 1.26] | 1.19 [1.13, 1.27] | ladder | 7,757 | 7.30 / 7.30 | 9.99 / 10.12 | 38.6 |
| 18.42 (x8) | 0.80 [0.70, 0.87] | 0.78 [0.69, 0.86] | pool | 1.05 [0.97, 1.14] | 1.03 [0.92, 1.15] | open | 6,429 | 4.34 / 4.19 | 7.34 / 7.27 | 40.6 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 0.67 [0.59, 0.71] | 0.63 [0.57, 0.68] | pool | 0.68 [0.64, 0.73] | 0.41 [0.31, 0.53] | pool | 11,009 | 6.18 / 5.83 | 8.10 / 4.94 | 37.2 |
| 1.73 (x0.75) | 0.67 [0.61, 0.71] | 0.64 [0.59, 0.69] | pool | 0.68 [0.64, 0.76] | 0.47 [0.36, 0.58] | pool | 10,892 | 6.11 / 5.83 | 8.07 / 5.66 | 36.8 |
| 2.30 (x1) | 0.65 [0.60, 0.70] | 0.63 [0.58, 0.66] | pool | 0.66 [0.63, 0.71] | 0.51 [0.44, 0.57] | pool | 10,738 | 5.85 / 5.65 | 7.77 / 6.00 | 36.8 |
| 3.45 (x1.5) | 0.66 [0.62, 0.71] | 0.64 [0.59, 0.69] | pool | 0.70 [0.64, 0.78] | 0.49 [0.43, 0.56] | pool | 10,172 | 5.67 / 5.46 | 7.71 / 5.42 | 36.2 |
| 4.60 (x2) | 0.68 [0.65, 0.75] | 0.67 [0.63, 0.73] | pool | 0.73 [0.69, 0.79] | 0.57 [0.51, 0.66] | pool | 9,748 | 5.55 / 5.45 | 7.73 / 6.05 | 36.0 |
| 9.21 (x4) | 0.85 [0.79, 0.90] | 0.83 [0.77, 0.88] | pool | 0.90 [0.85, 0.98] | 0.83 [0.74, 0.89] | pool | 8,332 | 5.98 / 5.79 | 8.13 / 7.55 | 38.2 |
| 18.42 (x8) | 0.78 [0.68, 0.89] | 0.75 [0.66, 0.85] | pool | 1.02 [0.93, 1.11] | 1.01 [0.92, 1.11] | open | 6,001 | 3.92 / 3.80 | 6.63 / 6.63 | 40.6 |

## EUR/CHF, fall of 1.2 per cent, first 600 seconds, 100 seeds

Pool: loss 521, saving 0.95 bp on 2 units and 1.04 on 20 (charged 0.98 and 1.23), peak 4.9 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 1.55 [1.45, 1.62] | 1.52 [1.43, 1.59] | ladder | 2.59 [2.40, 2.87] | 2.33 [2.13, 2.48] | ladder | 505 | 1.44 / 1.45 | 2.62 / 2.79 | 2.9 |
| 1.73 (x0.75) | 1.40 [1.31, 1.48] | 1.39 [1.29, 1.47] | ladder | 2.58 [2.40, 2.86] | 2.32 [2.14, 2.48] | ladder | 464 | 1.18 / 1.22 | 2.40 / 2.55 | 3.1 |
| 2.30 (x1) | 1.15 [1.05, 1.23] | 1.15 [1.07, 1.22] | ladder | 2.37 [2.19, 2.61] | 2.13 [1.97, 2.28] | ladder | 451 | 0.95 / 0.98 | 2.14 / 2.28 | 3.4 |
| 3.45 (x1.5) | 0.78 [0.66, 0.82] | 0.77 [0.71, 0.82] | pool | 2.11 [1.94, 2.31] | 1.94 [1.79, 2.08] | ladder | 392 | 0.56 / 0.57 | 1.66 / 1.79 | 4.1 |
| 4.60 (x2) | 0.23 [0.12, 0.32] | 0.27 [0.13, 0.37] | pool | 1.63 [1.51, 1.81] | 1.56 [1.42, 1.67] | ladder | 366 | 0.15 / 0.18 | 1.20 / 1.35 | 5.2 |
| 9.21 (x4) | n/a | n/a | no saving | n/a | n/a | open | 228 | -1.64 / -1.64 | -0.55 / -0.20 | 9.5 |
| 18.42 (x8) | 1.29 [0.40, 2.11] | 1.55 [0.50, 2.38] | open | 3.13 [2.41, 4.69] | 3.95 [3.00, 5.55] | ladder | 66 | 0.15 / 0.19 | 0.41 / 0.61 | 18.6 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 0.54 [0.50, 0.57] | 0.53 [0.49, 0.56] | pool | n/a | n/a | no saving | 1,058 | 1.04 / 1.06 | -0.54 / -0.48 | 19.2 |
| 1.73 (x0.75) | 0.69 [0.64, 0.73] | 0.69 [0.64, 0.72] | pool | 1.26 [1.12, 1.38] | 1.12 [0.97, 1.21] | open | 817 | 1.03 / 1.06 | 2.06 / 2.16 | 16.9 |
| 2.30 (x1) | 0.90 [0.79, 0.95] | 0.89 [0.80, 0.94] | pool | 2.00 [1.82, 2.21] | 1.79 [1.63, 1.91] | quoter | 561 | 0.92 / 0.94 | 2.25 / 2.38 | 10.2 |
| 3.45 (x1.5) | 0.54 [0.45, 0.63] | 0.56 [0.47, 0.62] | pool | 1.88 [1.70, 2.07] | 1.73 [1.56, 1.85] | quoter | 453 | 0.45 / 0.47 | 1.71 / 1.85 | 6.3 |
| 4.60 (x2) | 0.15 [0.02, 0.24] | 0.17 [0.07, 0.26] | pool | 1.52 [1.40, 1.72] | 1.48 [1.35, 1.63] | quoter | 392 | 0.10 / 0.12 | 1.19 / 1.37 | 4.7 |
| 9.21 (x4) | n/a | 0.07 (unstable) | open | 1.02 [0.17, 1.34] | 1.09 [0.57, 1.46] | open | 242 | -0.04 / 0.03 | 0.50 / 0.62 | 9.4 |
| 18.42 (x8) | 0.82 (unstable) | 1.11 [0.17, 2.26] | open | 3.41 [1.61, 4.97] | 4.12 [2.64, 5.92] | quoter | 52 | 0.08 / 0.11 | 0.35 / 0.50 | 18.6 |

## EUR/CHF, fall of 14.4 per cent, first 600 seconds, 100 seeds

Pool: loss 10,988, saving 7.79 bp on 2 units and 8.48 on 20 (charged 7.82 and 8.38), peak 35.5 bp.


Loss per basis point saved, pool over the ladder. Below 1 the pool is cheaper.

| Price of the ladder, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 1.56 [1.43, 1.73] | 1.56 [1.42, 1.73] | ladder | 2.08 [1.92, 2.27] | 2.11 [1.91, 2.26] | ladder | 9,849 | 10.86 / 10.90 | 15.82 / 15.82 | 41.0 |
| 1.73 (x0.75) | 1.58 [1.45, 1.76] | 1.58 [1.45, 1.74] | ladder | 2.10 [1.95, 2.30] | 2.12 [1.94, 2.30] | ladder | 9,666 | 10.79 / 10.85 | 15.63 / 15.63 | 40.4 |
| 2.30 (x1) | 1.60 [1.47, 1.78] | 1.61 [1.46, 1.77] | ladder | 2.15 [2.00, 2.35] | 2.17 [1.98, 2.35] | ladder | 9,385 | 10.66 / 10.72 | 15.58 / 15.54 | 39.4 |
| 3.45 (x1.5) | 1.62 [1.48, 1.79] | 1.61 [1.48, 1.78] | ladder | 2.15 [2.01, 2.36] | 2.19 [2.00, 2.36] | ladder | 9,115 | 10.43 / 10.46 | 15.13 / 15.20 | 39.1 |
| 4.60 (x2) | 1.61 [1.48, 1.81] | 1.62 [1.48, 1.79] | ladder | 2.15 [2.01, 2.38] | 2.18 [2.00, 2.39] | ladder | 8,991 | 10.23 / 10.34 | 14.94 / 14.98 | 39.3 |
| 9.21 (x4) | 1.74 [1.60, 1.96] | 1.76 [1.60, 1.95] | ladder | 2.31 [2.15, 2.54] | 2.33 [2.12, 2.52] | ladder | 7,766 | 9.57 / 9.72 | 13.86 / 13.80 | 38.6 |
| 18.42 (x8) | 1.51 [1.36, 1.75] | 1.51 [1.34, 1.73] | ladder | 2.14 [1.98, 2.42] | 2.11 [1.89, 2.37] | ladder | 6,570 | 7.05 / 7.05 | 10.85 / 10.56 | 40.6 |

Loss per basis point saved, pool over the quoter. Below 1 the pool is cheaper.

| Price of the quoter, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.15 (x0.5) | 1.21 [1.10, 1.33] | 1.17 [1.06, 1.29] | quoter | 1.50 [1.38, 1.64] | 1.22 [1.06, 1.39] | quoter | 11,034 | 9.46 / 9.15 | 12.74 / 10.23 | 37.5 |
| 1.73 (x0.75) | 1.27 [1.16, 1.41] | 1.26 [1.14, 1.38] | quoter | 1.54 [1.40, 1.70] | 1.34 [1.19, 1.47] | quoter | 10,890 | 9.79 / 9.76 | 12.95 / 11.11 | 37.3 |
| 2.30 (x1) | 1.28 [1.18, 1.43] | 1.26 [1.16, 1.41] | quoter | 1.51 [1.40, 1.68] | 1.36 [1.19, 1.52] | quoter | 10,850 | 9.84 / 9.73 | 12.62 / 11.28 | 36.8 |
| 3.45 (x1.5) | 1.32 [1.21, 1.49] | 1.31 [1.19, 1.45] | quoter | 1.57 [1.42, 1.76] | 1.39 [1.25, 1.56] | quoter | 10,259 | 9.63 / 9.55 | 12.39 / 10.88 | 36.2 |
| 4.60 (x2) | 1.38 [1.27, 1.56] | 1.38 [1.26, 1.51] | quoter | 1.64 [1.49, 1.84] | 1.55 [1.39, 1.74] | quoter | 9,796 | 9.58 / 9.61 | 12.39 / 11.61 | 36.1 |
| 9.21 (x4) | 1.54 [1.41, 1.74] | 1.53 [1.39, 1.71] | quoter | 1.98 [1.81, 2.21] | 1.88 [1.64, 2.06] | quoter | 8,376 | 9.14 / 9.14 | 12.83 / 12.00 | 38.2 |
| 18.42 (x8) | 2.02 [1.76, 2.25] | 2.01 [1.76, 2.25] | quoter | 2.58 [2.30, 2.89] | 2.63 [2.29, 2.89] | quoter | 6,011 | 8.59 / 8.59 | 11.99 / 12.04 | 40.7 |
