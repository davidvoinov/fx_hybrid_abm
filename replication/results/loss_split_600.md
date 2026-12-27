# Loss by counterparty in the first 600 seconds

Development seeds. Units: base units for volume, quote units for losses and fees. Trades are valued at the latent price when they happen, minus signs are gains. All cells are separate medians over seeds, so the parts of a row need not sum to its total.

## Pool

| Settings, fall | Seeds | Volume, customers | Volume, arbitrage | Loss, customers | Loss, arbitrage | Fees, customers | Fees, arbitrage | Fall in reserves %, customers | Arbitrage | Repricing | Withdrawals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EUR/USD, 1.2 | 100 | 324 | 1,027 | 168 | 383 | 3.3 | 10.1 | 0.025 | 0.06 | 0.6 | 100 |
| EUR/USD, 2.5 | 100 | 305 | 1,905 | 271 | 1,080 | 3.0 | 18.6 | 0.043 | 0.16 | 1.3 | 100 |
| EUR/USD, 5.0 | 100 | 330 | 2,716 | 589 | 2,601 | 3.2 | 25.9 | 0.091 | 0.40 | 2.6 | 93 |
| EUR/USD, 7.5 | 100 | 381 | 2,908 | 1,161 | 4,170 | 3.5 | 27.1 | 0.179 | 0.64 | 3.9 | 99 |
| EUR/USD, 10.0 | 100 | 398 | 3,182 | 1,932 | 5,637 | 3.6 | 29.1 | 0.307 | 0.89 | 5.3 | 99 |
| EUR/USD, 14.4 | 100 | 365 | 3,241 | 2,631 | 9,729 | 3.2 | 28.3 | 0.428 | 1.55 | 7.8 | 98 |
| EUR/CHF, 1.2 | 100 | 358 | 744 | 237 | 278 | 3.6 | 7.3 | 0.033 | 0.04 | 0.6 | 100 |
| EUR/CHF, 2.5 | 100 | 358 | 2,125 | 406 | 915 | 3.6 | 20.8 | 0.057 | 0.13 | 1.3 | 86 |
| EUR/CHF, 5.0 | 100 | 367 | 4,774 | 696 | 2,389 | 3.5 | 45.7 | 0.097 | 0.33 | 2.6 | 94 |
| EUR/CHF, 10.0 | 100 | 354 | 8,496 | 1,558 | 5,684 | 3.2 | 77.8 | 0.220 | 0.81 | 5.3 | 99 |
| EUR/CHF, 14.4 | 100 | 284 | 9,833 | 1,742 | 9,429 | 2.5 | 86.2 | 0.249 | 1.37 | 7.8 | 98 |

## Ladder and quoter

No fee columns and no withdrawals exist for these two designs.

| Settings, fall | Design | Seeds | Volume, directional customers | Volume, other customers | Volume, sale that opens the shock | Volume, fast providers | Volume, dealers | Volume, design's own orders | Loss, directional customers | Loss, other customers | Loss, sale that opens the shock | Loss, fast providers | Loss, dealers | Loss, design's own orders | Loss, all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EUR/USD, 1.2 | ladder | 100 | 496 | 191 | 65 | 126 | 16 | 19 | 354 | 3 | 77 | 110 | 8 | -22 | 546 |
| EUR/USD, 1.2 | quoter | 100 | 548 | 207 | 116 | 122 | 16 | 19 | 411 | 6 | 138 | 118 | 7 | -22 | 649 |
| EUR/USD, 2.5 | ladder | 100 | 1,065 | 142 | 65 | 129 | 113 | 43 | 1,463 | 8 | 161 | 209 | 114 | -85 | 1,862 |
| EUR/USD, 2.5 | quoter | 100 | 880 | 110 | 116 | 124 | 186 | 44 | 1,532 | 11 | 288 | 216 | 148 | -94 | 2,063 |
| EUR/USD, 5.0 | ladder | 100 | 1,013 | 166 | 65 | 124 | 450 | 36 | 3,045 | 13 | 324 | 279 | 405 | -138 | 3,880 |
| EUR/USD, 5.0 | quoter | 100 | 726 | 102 | 116 | 132 | 392 | 33 | 2,796 | 10 | 578 | 358 | 614 | -140 | 4,145 |
| EUR/USD, 7.5 | ladder | 100 | 1,040 | 172 | 65 | 114 | 435 | 36 | 4,688 | 17 | 486 | 399 | 577 | -206 | 5,940 |
| EUR/USD, 7.5 | quoter | 100 | 697 | 106 | 116 | 113 | 396 | 33 | 4,092 | 14 | 868 | 520 | 964 | -208 | 6,161 |
| EUR/USD, 10.0 | ladder | 100 | 946 | 166 | 65 | 99 | 380 | 30 | 6,445 | 18 | 649 | 521 | 646 | -226 | 7,985 |
| EUR/USD, 10.0 | quoter | 100 | 707 | 109 | 116 | 110 | 374 | 27 | 5,638 | 15 | 1,158 | 713 | 1,095 | -224 | 8,286 |
| EUR/USD, 14.4 | ladder | 100 | 926 | 162 | 65 | 86 | 346 | 26 | 9,530 | 29 | 935 | 773 | 804 | -303 | 11,602 |
| EUR/USD, 14.4 | quoter | 100 | 749 | 110 | 116 | 111 | 330 | 28 | 8,769 | 24 | 1,669 | 1,008 | 1,300 | -317 | 12,194 |
| EUR/CHF, 1.2 | ladder | 100 | 507 | 196 | 57 | 70 | 0 | 21 | 364 | 3 | 68 | 39 | 0 | -24 | 451 |
| EUR/CHF, 1.2 | quoter | 100 | 551 | 206 | 114 | 76 | 0 | 18 | 417 | 5 | 135 | 50 | 0 | -20 | 561 |
| EUR/CHF, 2.5 | ladder | 100 | 1,098 | 90 | 57 | 42 | 1 | 47 | 1,485 | 11 | 142 | 48 | 0 | -88 | 1,603 |
| EUR/CHF, 2.5 | quoter | 100 | 960 | 129 | 114 | 54 | 7 | 62 | 1,528 | 14 | 282 | 74 | 2 | -108 | 1,777 |
| EUR/CHF, 5.0 | ladder | 100 | 780 | 153 | 57 | 16 | 170 | 290 | 2,846 | -8 | 284 | 47 | 64 | -519 | 2,667 |
| EUR/CHF, 5.0 | quoter | 100 | 515 | 144 | 114 | 25 | 477 | 238 | 1,996 | 29 | 566 | 58 | 237 | -506 | 2,314 |
| EUR/CHF, 10.0 | ladder | 100 | 766 | 149 | 57 | 18 | 396 | 349 | 5,776 | -34 | 569 | 112 | 530 | -1,186 | 5,887 |
| EUR/CHF, 10.0 | quoter | 100 | 544 | 122 | 114 | 42 | 623 | 184 | 4,335 | 56 | 1,134 | 158 | 1,590 | -818 | 6,450 |
| EUR/CHF, 14.4 | ladder | 100 | 852 | 154 | 57 | 16 | 310 | 368 | 9,326 | -24 | 820 | 137 | 838 | -1,578 | 9,385 |
| EUR/CHF, 14.4 | quoter | 100 | 733 | 116 | 114 | 44 | 387 | 200 | 8,424 | 89 | 1,633 | 265 | 1,690 | -1,016 | 10,850 |

## Shares and the stock of base

The opening sale of the shock counts as a customer trade. What is missing to 100 per cent went to fast providers and dealers. The last column values the base units in stock and is no part of the loss.

| Settings, fall | Design | Loss net of fees | To customers, % | To arbitrage, % | Fall in value of the stock |
|---|---|---|---|---|---|
| EUR/USD, 1.2 | pool | 544 | 31 | 69 | 5,712 |
| EUR/USD, 1.2 | ladder | 546 | 80 | none | 5,712 |
| EUR/USD, 1.2 | quoter | 649 | 84 | none | 5,714 |
| EUR/USD, 2.5 | pool | 1,332 | 20 | 80 | 11,899 |
| EUR/USD, 2.5 | ladder | 1,862 | 88 | none | 11,897 |
| EUR/USD, 2.5 | quoter | 2,063 | 86 | none | 11,901 |
| EUR/USD, 5.0 | pool | 3,216 | 19 | 81 | 23,798 |
| EUR/USD, 5.0 | ladder | 3,880 | 87 | none | 23,800 |
| EUR/USD, 5.0 | quoter | 4,145 | 80 | none | 23,802 |
| EUR/USD, 7.5 | pool | 5,289 | 21 | 79 | 35,697 |
| EUR/USD, 7.5 | ladder | 5,940 | 87 | none | 35,703 |
| EUR/USD, 7.5 | quoter | 6,161 | 80 | none | 35,702 |
| EUR/USD, 10.0 | pool | 7,771 | 25 | 75 | 47,599 |
| EUR/USD, 10.0 | ladder | 7,985 | 88 | none | 47,603 |
| EUR/USD, 10.0 | quoter | 8,286 | 81 | none | 47,603 |
| EUR/USD, 14.4 | pool | 12,226 | 21 | 79 | 68,535 |
| EUR/USD, 14.4 | ladder | 11,602 | 89 | none | 68,546 |
| EUR/USD, 14.4 | quoter | 12,194 | 83 | none | 68,544 |
| EUR/CHF, 1.2 | pool | 521 | 46 | 54 | 5,712 |
| EUR/CHF, 1.2 | ladder | 451 | 96 | none | 5,712 |
| EUR/CHF, 1.2 | quoter | 561 | 95 | none | 5,713 |
| EUR/CHF, 2.5 | pool | 1,327 | 31 | 69 | 11,900 |
| EUR/CHF, 2.5 | ladder | 1,603 | 102 | none | 11,900 |
| EUR/CHF, 2.5 | quoter | 1,777 | 102 | none | 11,903 |
| EUR/CHF, 5.0 | pool | 3,032 | 23 | 77 | 23,798 |
| EUR/CHF, 5.0 | ladder | 2,667 | 114 | none | 23,803 |
| EUR/CHF, 5.0 | quoter | 2,314 | 108 | none | 23,804 |
| EUR/CHF, 10.0 | pool | 7,160 | 21 | 79 | 47,600 |
| EUR/CHF, 10.0 | ladder | 5,887 | 108 | none | 47,603 |
| EUR/CHF, 10.0 | quoter | 6,450 | 84 | none | 47,603 |
| EUR/CHF, 14.4 | pool | 10,988 | 15 | 85 | 68,538 |
| EUR/CHF, 14.4 | ladder | 9,385 | 106 | none | 68,547 |
| EUR/CHF, 14.4 | quoter | 10,850 | 91 | none | 68,548 |
