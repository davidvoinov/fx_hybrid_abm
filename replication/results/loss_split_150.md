# Loss by counterparty in the first 150 seconds

Development seeds. Units: base units for volume, quote units for losses and fees. Trades are valued at the latent price when they happen, minus signs are gains. All cells are separate medians over seeds, so the parts of a row need not sum to its total.

## Pool

| Settings, fall | Seeds | Volume, customers | Volume, arbitrage | Loss, customers | Loss, arbitrage | Fees, customers | Fees, arbitrage | Fall in reserves %, customers | Arbitrage | Repricing | Withdrawals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EUR/USD, 1.2 | 100 | 258 | 964 | 178 | 374 | 2.6 | 9.5 | 0.027 | 0.06 | 0.6 | 43 |
| EUR/USD, 2.5 | 100 | 207 | 1,790 | 276 | 1,075 | 2.1 | 17.5 | 0.044 | 0.16 | 1.3 | 43 |
| EUR/USD, 5.0 | 100 | 229 | 2,526 | 594 | 2,593 | 2.2 | 24.2 | 0.091 | 0.40 | 2.6 | 43 |
| EUR/USD, 7.5 | 100 | 271 | 2,706 | 1,166 | 4,154 | 2.5 | 25.4 | 0.180 | 0.64 | 3.9 | 43 |
| EUR/USD, 10.0 | 100 | 317 | 3,039 | 1,939 | 5,623 | 2.9 | 27.9 | 0.308 | 0.89 | 5.3 | 43 |
| EUR/USD, 14.4 | 100 | 283 | 3,057 | 2,637 | 9,723 | 2.4 | 26.8 | 0.428 | 1.55 | 7.8 | 43 |
| EUR/CHF, 1.2 | 100 | 336 | 342 | 236 | 179 | 3.4 | 3.4 | 0.033 | 0.02 | 0.6 | 30 |
| EUR/CHF, 2.5 | 100 | 330 | 2,009 | 406 | 906 | 3.3 | 19.6 | 0.057 | 0.13 | 1.3 | 30 |
| EUR/CHF, 5.0 | 100 | 242 | 4,432 | 701 | 2,341 | 2.3 | 42.5 | 0.099 | 0.32 | 2.6 | 30 |
| EUR/CHF, 10.0 | 100 | 240 | 8,241 | 1,565 | 5,665 | 2.2 | 75.6 | 0.221 | 0.81 | 5.3 | 30 |
| EUR/CHF, 14.4 | 100 | 181 | 9,513 | 1,744 | 9,401 | 1.6 | 83.6 | 0.251 | 1.37 | 7.8 | 30 |

## Ladder and quoter

No fee columns and no withdrawals exist for these two designs.

| Settings, fall | Design | Seeds | Volume, directional customers | Volume, other customers | Volume, sale that opens the shock | Volume, fast providers | Volume, dealers | Volume, design's own orders | Loss, directional customers | Loss, other customers | Loss, sale that opens the shock | Loss, fast providers | Loss, dealers | Loss, design's own orders | Loss, all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EUR/USD, 1.2 | ladder | 100 | 496 | 49 | 65 | 126 | 11 | 19 | 354 | 6 | 77 | 110 | 8 | -22 | 550 |
| EUR/USD, 1.2 | quoter | 100 | 548 | 53 | 116 | 122 | 10 | 19 | 411 | 8 | 138 | 118 | 7 | -22 | 650 |
| EUR/USD, 2.5 | ladder | 100 | 1,065 | 43 | 65 | 129 | 99 | 43 | 1,463 | 13 | 161 | 209 | 114 | -85 | 1,864 |
| EUR/USD, 2.5 | quoter | 100 | 880 | 27 | 116 | 124 | 156 | 44 | 1,532 | 12 | 288 | 216 | 148 | -94 | 2,064 |
| EUR/USD, 5.0 | ladder | 100 | 1,013 | 46 | 65 | 124 | 297 | 36 | 3,045 | 15 | 324 | 279 | 405 | -138 | 3,882 |
| EUR/USD, 5.0 | quoter | 100 | 726 | 20 | 116 | 129 | 346 | 33 | 2,796 | 10 | 578 | 357 | 618 | -140 | 4,149 |
| EUR/USD, 7.5 | ladder | 100 | 1,040 | 44 | 65 | 110 | 341 | 36 | 4,688 | 18 | 486 | 398 | 578 | -206 | 5,941 |
| EUR/USD, 7.5 | quoter | 100 | 697 | 22 | 116 | 111 | 365 | 33 | 4,092 | 15 | 868 | 520 | 965 | -208 | 6,162 |
| EUR/USD, 10.0 | ladder | 100 | 946 | 45 | 65 | 92 | 302 | 30 | 6,445 | 20 | 649 | 521 | 646 | -226 | 7,987 |
| EUR/USD, 10.0 | quoter | 100 | 707 | 23 | 116 | 108 | 337 | 27 | 5,638 | 17 | 1,158 | 713 | 1,095 | -224 | 8,289 |
| EUR/USD, 14.4 | ladder | 100 | 926 | 42 | 65 | 86 | 269 | 26 | 9,530 | 30 | 935 | 773 | 806 | -303 | 11,605 |
| EUR/USD, 14.4 | quoter | 100 | 749 | 24 | 116 | 110 | 289 | 28 | 8,769 | 25 | 1,669 | 1,008 | 1,301 | -317 | 12,196 |
| EUR/CHF, 1.2 | ladder | 100 | 507 | 46 | 57 | 70 | 0 | 21 | 364 | 5 | 68 | 39 | 0 | -24 | 453 |
| EUR/CHF, 1.2 | quoter | 100 | 551 | 46 | 114 | 76 | 0 | 18 | 417 | 7 | 135 | 50 | 0 | -20 | 563 |
| EUR/CHF, 2.5 | ladder | 100 | 1,098 | 36 | 57 | 42 | 0 | 47 | 1,485 | 15 | 142 | 48 | 0 | -88 | 1,605 |
| EUR/CHF, 2.5 | quoter | 100 | 960 | 33 | 114 | 54 | 2 | 62 | 1,528 | 16 | 282 | 74 | 2 | -108 | 1,780 |
| EUR/CHF, 5.0 | ladder | 100 | 780 | 22 | 57 | 15 | 12 | 194 | 2,846 | -1 | 284 | 47 | 47 | -416 | 2,793 |
| EUR/CHF, 5.0 | quoter | 100 | 515 | 16 | 114 | 20 | 19 | 168 | 1,996 | 28 | 566 | 54 | 78 | -443 | 2,172 |
| EUR/CHF, 10.0 | ladder | 100 | 766 | 20 | 57 | 14 | 40 | 180 | 5,776 | -8 | 569 | 102 | 319 | -825 | 5,970 |
| EUR/CHF, 10.0 | quoter | 100 | 544 | 16 | 114 | 33 | 420 | 154 | 4,335 | 50 | 1,134 | 151 | 1,481 | -757 | 6,357 |
| EUR/CHF, 14.4 | ladder | 100 | 852 | 20 | 57 | 14 | 61 | 170 | 9,326 | 13 | 820 | 134 | 610 | -1,046 | 9,847 |
| EUR/CHF, 14.4 | quoter | 100 | 732 | 15 | 114 | 36 | 250 | 150 | 8,424 | 78 | 1,633 | 251 | 1,601 | -954 | 10,738 |

## Shares and the stock of base

The opening sale of the shock counts as a customer trade. What is missing to 100 per cent went to fast providers and dealers. The last column values the base units in stock and is no part of the loss.

| Settings, fall | Design | Loss net of fees | To customers, % | To arbitrage, % | Fall in value of the stock |
|---|---|---|---|---|---|
| EUR/USD, 1.2 | pool | 545 | 32 | 68 | 5,722 |
| EUR/USD, 1.2 | ladder | 550 | 80 | none | 5,721 |
| EUR/USD, 1.2 | quoter | 650 | 84 | none | 5,724 |
| EUR/USD, 2.5 | pool | 1,334 | 21 | 79 | 11,905 |
| EUR/USD, 2.5 | ladder | 1,864 | 88 | none | 11,911 |
| EUR/USD, 2.5 | quoter | 2,064 | 86 | none | 11,912 |
| EUR/USD, 5.0 | pool | 3,221 | 19 | 81 | 23,802 |
| EUR/USD, 5.0 | ladder | 3,882 | 87 | none | 23,811 |
| EUR/USD, 5.0 | quoter | 4,149 | 80 | none | 23,810 |
| EUR/USD, 7.5 | pool | 5,276 | 21 | 79 | 35,700 |
| EUR/USD, 7.5 | ladder | 5,941 | 87 | none | 35,707 |
| EUR/USD, 7.5 | quoter | 6,162 | 80 | none | 35,709 |
| EUR/USD, 10.0 | pool | 7,773 | 25 | 75 | 47,600 |
| EUR/USD, 10.0 | ladder | 7,987 | 88 | none | 47,609 |
| EUR/USD, 10.0 | quoter | 8,289 | 81 | none | 47,610 |
| EUR/USD, 14.4 | pool | 12,229 | 21 | 79 | 68,540 |
| EUR/USD, 14.4 | ladder | 11,605 | 89 | none | 68,554 |
| EUR/USD, 14.4 | quoter | 12,196 | 83 | none | 68,553 |
| EUR/CHF, 1.2 | pool | 418 | 57 | 43 | 5,716 |
| EUR/CHF, 1.2 | ladder | 453 | 96 | none | 5,718 |
| EUR/CHF, 1.2 | quoter | 563 | 95 | none | 5,719 |
| EUR/CHF, 2.5 | pool | 1,314 | 31 | 69 | 11,904 |
| EUR/CHF, 2.5 | ladder | 1,605 | 102 | none | 11,908 |
| EUR/CHF, 2.5 | quoter | 1,780 | 102 | none | 11,908 |
| EUR/CHF, 5.0 | pool | 3,005 | 23 | 77 | 23,808 |
| EUR/CHF, 5.0 | ladder | 2,793 | 112 | none | 23,807 |
| EUR/CHF, 5.0 | quoter | 2,172 | 115 | none | 23,807 |
| EUR/CHF, 10.0 | pool | 7,157 | 21 | 79 | 47,602 |
| EUR/CHF, 10.0 | ladder | 5,970 | 107 | none | 47,607 |
| EUR/CHF, 10.0 | quoter | 6,357 | 86 | none | 47,607 |
| EUR/CHF, 14.4 | pool | 10,990 | 15 | 85 | 68,546 |
| EUR/CHF, 14.4 | ladder | 9,847 | 103 | none | 68,552 |
| EUR/CHF, 14.4 | quoter | 10,738 | 91 | none | 68,552 |
