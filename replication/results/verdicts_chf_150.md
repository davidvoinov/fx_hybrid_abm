# EUR/CHF, 150 seconds after the shock

The table counts how many settings of each group leave the pool dearer than, cheaper than, or not separated from the quoter and the ladder by loss per basis point of benefit. A setting counts as dearer or cheaper only when the whole 95% bootstrap interval is on one side of 1. 'unclear' is an interval that contains 1, 'undefined' a median loss or benefit that is not positive or changes sign in more than 5% of the bootstrap draws. A setting that gives the same numbers as the base case or as a setting already counted, because its limit is never reached, is left out.

Each cell reads dearer / unclear / cheaper / undefined.

## Shock 1.2%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 3 / 0 / 0 / 0 | 0 / 0 / 3 / 0 |
| matching rule | 5 | 1 / 0 / 4 / 0 | 2 / 3 / 0 / 0 | 1 / 0 / 4 / 0 | 3 / 1 / 1 / 0 | 0 / 0 / 4 / 1 | 5 / 0 / 0 / 0 | 1 / 0 / 4 / 0 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 3 / 2 / 0 | 0 / 0 / 5 / 0 | 0 / 3 / 2 / 0 | 0 / 0 / 5 / 0 | 3 / 0 / 2 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 0 / 1 / 10 / 0 | 3 / 3 / 5 / 0 | 0 / 1 / 10 / 0 | 3 / 3 / 5 / 0 | 0 / 0 / 9 / 2 | 2 / 0 / 7 / 2 | 0 / 1 / 10 / 0 |
| provider rules | 8 | 0 / 1 / 7 / 0 | 1 / 4 / 1 / 2 | 1 / 0 / 7 / 0 | 3 / 4 / 1 / 0 | 0 / 0 / 8 / 0 | 8 / 0 / 0 / 0 | 0 / 0 / 8 / 0 |
| market assumptions | 6 | 0 / 0 / 6 / 0 | 0 / 6 / 0 / 0 | 0 / 0 / 6 / 0 | 0 / 6 / 0 / 0 | 0 / 0 / 6 / 0 | 6 / 0 / 0 / 0 | 0 / 0 / 6 / 0 |
| fees | 6 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 0 / 0 / 6 / 0 | 6 / 0 / 0 / 0 | 4 / 0 / 0 / 2 |
| All | 44 | 4 / 2 / 35 / 3 | 9 / 19 / 11 / 5 | 5 / 1 / 35 / 3 | 12 / 17 / 12 / 3 | 0 / 0 / 41 / 3 | 33 / 0 / 9 / 2 | 5 / 1 / 36 / 2 |

## Shock 1.2%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 15 | 3 / 0 / 12 / 0 | 7 / 8 / 0 / 0 | 3 / 0 / 12 / 0 | 6 / 9 / 0 / 0 | 0 / 0 / 9 / 6 | 15 / 0 / 0 / 0 | 3 / 0 / 12 / 0 |
| matching rule | 4 | 1 / 1 / 1 / 1 | 3 / 0 / 0 / 1 | 1 / 1 / 1 / 1 | 3 / 0 / 0 / 1 | 0 / 0 / 2 / 2 | 3 / 0 / 0 / 1 | 1 / 1 / 1 / 1 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 5 / 0 / 0 / 0 | 0 / 0 / 5 / 0 | 5 / 0 / 0 / 0 | 0 / 0 / 5 / 0 | 3 / 2 / 0 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 3 / 3 / 5 / 0 | 7 / 0 / 4 / 0 | 3 / 3 / 5 / 0 | 7 / 0 / 4 / 0 | 0 / 0 / 9 / 2 | 2 / 1 / 6 / 2 | 3 / 3 / 5 / 0 |
| provider rules | 8 | 1 / 0 / 7 / 0 | 5 / 1 / 0 / 2 | 1 / 0 / 7 / 0 | 7 / 1 / 0 / 0 | 0 / 0 / 8 / 0 | 8 / 0 / 0 / 0 | 0 / 0 / 8 / 0 |
| market assumptions | 6 | 0 / 2 / 4 / 0 | 6 / 0 / 0 / 0 | 0 / 2 / 4 / 0 | 6 / 0 / 0 / 0 | 0 / 0 / 6 / 0 | 6 / 0 / 0 / 0 | 0 / 2 / 4 / 0 |
| fees | 6 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 3 / 0 / 0 / 3 | 0 / 0 / 6 / 0 | 6 / 0 / 0 / 0 | 4 / 0 / 0 / 2 |
| All | 55 | 11 / 6 / 34 / 4 | 36 / 9 / 4 / 6 | 11 / 6 / 34 / 4 | 37 / 10 / 4 / 4 | 0 / 0 / 45 / 10 | 43 / 3 / 6 / 3 | 11 / 6 / 35 / 3 |

## Shock 5.0%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| arbitrage | 5 | 0 / 3 / 2 / 0 | 2 / 2 / 1 / 0 | 0 / 3 / 2 / 0 | 0 / 1 / 4 / 0 | 0 / 1 / 2 / 2 | 2 / 1 / 2 / 0 | 0 / 3 / 2 / 0 |
| reference price | 11 | 4 / 3 / 4 / 0 | 5 / 2 / 4 / 0 | 4 / 3 / 4 / 0 | 0 / 5 / 6 / 0 | 3 / 0 / 5 / 3 | 3 / 1 / 5 / 2 | 1 / 4 / 6 / 0 |
| fees | 6 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 4 / 0 / 0 / 2 | 3 / 3 / 0 / 0 | 6 / 0 / 0 / 0 |
| All | 22 | 10 / 6 / 6 / 0 | 13 / 4 / 5 / 0 | 10 / 6 / 6 / 0 | 6 / 6 / 10 / 0 | 7 / 1 / 7 / 7 | 8 / 5 / 7 / 2 | 7 / 7 / 8 / 0 |

## Shock 5.0%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| arbitrage | 5 | 2 / 1 / 2 / 0 | 3 / 2 / 0 / 0 | 2 / 1 / 2 / 0 | 3 / 2 / 0 / 0 | 1 / 0 / 3 / 1 | 2 / 1 / 2 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 5 / 2 / 4 / 0 | 7 / 0 / 4 / 0 | 5 / 2 / 4 / 0 | 7 / 0 / 4 / 0 | 3 / 0 / 5 / 3 | 3 / 1 / 5 / 2 | 0 / 4 / 7 / 0 |
| fees | 6 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 1 / 3 / 0 / 2 | 3 / 3 / 0 / 0 | 6 / 0 / 0 / 0 |
| All | 22 | 13 / 3 / 6 / 0 | 16 / 2 / 4 / 0 | 13 / 3 / 6 / 0 | 16 / 2 / 4 / 0 | 5 / 3 / 8 / 6 | 8 / 5 / 7 / 2 | 6 / 4 / 12 / 0 |

## Shock 14.4%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 3 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 0 / 0 / 3 / 0 |
| matching rule | 5 | 1 / 0 / 4 / 0 | 1 / 0 / 4 / 0 | 1 / 0 / 4 / 0 | 1 / 0 / 4 / 0 | 4 / 0 / 0 / 1 | 3 / 1 / 0 / 1 | 0 / 1 / 4 / 0 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 2 / 1 / 2 / 0 | 1 / 1 / 3 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 4 / 1 / 4 / 2 | 3 / 2 / 5 / 1 | 0 / 0 / 11 / 0 |
| provider rules | 8 | 2 / 0 / 6 / 0 | 2 / 1 / 5 / 0 | 2 / 0 / 6 / 0 | 2 / 0 / 6 / 0 | 5 / 0 / 0 / 3 | 5 / 3 / 0 / 0 | 0 / 0 / 6 / 2 |
| market assumptions | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 1 / 10 / 0 | 0 / 0 / 11 / 0 | 11 / 0 / 0 / 0 | 10 / 1 / 0 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 3 / 2 / 1 / 0 | 3 / 1 / 2 / 0 | 3 / 1 / 2 / 0 | 3 / 0 / 3 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 3 / 0 / 3 / 0 |
| All | 49 | 6 / 2 / 41 / 0 | 6 / 2 / 41 / 0 | 6 / 2 / 41 / 0 | 6 / 0 / 43 / 0 | 35 / 2 / 6 / 6 | 31 / 8 / 8 / 2 | 3 / 1 / 43 / 2 |

## Shock 14.4%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 15 | 1 / 2 / 12 / 0 | 3 / 2 / 10 / 0 | 1 / 2 / 12 / 0 | 2 / 3 / 10 / 0 | 15 / 0 / 0 / 0 | 14 / 1 / 0 / 0 | 0 / 0 / 15 / 0 |
| matching rule | 4 | 1 / 0 / 2 / 1 | 1 / 0 / 2 / 1 | 1 / 0 / 2 / 1 | 1 / 0 / 2 / 1 | 3 / 0 / 0 / 1 | 2 / 1 / 0 / 1 | 0 / 0 / 3 / 1 |
| arbitrage | 5 | 0 / 1 / 4 / 0 | 1 / 1 / 3 / 0 | 0 / 1 / 4 / 0 | 1 / 1 / 3 / 0 | 2 / 0 / 3 / 0 | 1 / 1 / 3 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 2 / 3 / 6 / 0 | 4 / 1 / 6 / 0 | 2 / 3 / 6 / 0 | 4 / 1 / 6 / 0 | 4 / 0 / 5 / 2 | 3 / 2 / 5 / 1 | 0 / 0 / 11 / 0 |
| provider rules | 8 | 3 / 1 / 4 / 0 | 5 / 1 / 2 / 0 | 3 / 1 / 4 / 0 | 5 / 1 / 2 / 0 | 5 / 0 / 0 / 3 | 5 / 2 / 1 / 0 | 0 / 0 / 6 / 2 |
| market assumptions | 11 | 0 / 0 / 11 / 0 | 0 / 6 / 5 / 0 | 0 / 0 / 11 / 0 | 0 / 7 / 4 / 0 | 11 / 0 / 0 / 0 | 9 / 2 / 0 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 3 / 0 / 3 / 0 |
| All | 60 | 13 / 7 / 39 / 1 | 20 / 11 / 28 / 1 | 13 / 7 / 39 / 1 | 19 / 13 / 27 / 1 | 46 / 0 / 8 / 6 | 40 / 9 / 9 / 2 | 3 / 0 / 54 / 3 |

