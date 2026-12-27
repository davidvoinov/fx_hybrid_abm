# EUR/USD, 150 seconds after the shock

The table counts how many settings of each group leave the pool dearer than, cheaper than, or not separated from the quoter and the ladder by loss per basis point of benefit. A setting counts as dearer or cheaper only when the whole 95% bootstrap interval is on one side of 1. 'unclear' is an interval that contains 1, 'undefined' a median loss or benefit that is not positive or changes sign in more than 5% of the bootstrap draws. A setting that gives the same numbers as the base case or as a setting already counted, because its limit is never reached, is left out.

Each cell reads dearer / unclear / cheaper / undefined.

## Shock 1.2%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 3 | 0 / 0 / 3 / 0 | 0 / 3 / 0 / 0 | 0 / 0 / 3 / 0 | 0 / 3 / 0 / 0 | 0 / 3 / 0 / 0 | 3 / 0 / 0 / 0 | 0 / 0 / 3 / 0 |
| matching rule | 5 | 2 / 1 / 2 / 0 | 3 / 2 / 0 / 0 | 2 / 1 / 2 / 0 | 3 / 2 / 0 / 0 | 0 / 3 / 0 / 2 | 5 / 0 / 0 / 0 | 2 / 1 / 2 / 0 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 3 / 2 / 0 | 0 / 0 / 5 / 0 | 0 / 3 / 2 / 0 | 0 / 2 / 3 / 0 | 3 / 0 / 2 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 1 / 3 / 7 / 0 | 5 / 3 / 3 / 0 | 1 / 3 / 7 / 0 | 5 / 3 / 3 / 0 | 0 / 2 / 9 / 0 | 3 / 0 / 8 / 0 | 0 / 4 / 7 / 0 |
| provider rules | 7 | 1 / 0 / 6 / 0 | 1 / 5 / 1 / 0 | 1 / 0 / 6 / 0 | 1 / 5 / 1 / 0 | 0 / 7 / 0 / 0 | 4 / 3 / 0 / 0 | 0 / 0 / 7 / 0 |
| market assumptions | 11 | 0 / 0 / 11 / 0 | 3 / 8 / 0 / 0 | 0 / 0 / 11 / 0 | 2 / 9 / 0 / 0 | 0 / 9 / 2 / 0 | 10 / 1 / 0 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 3 / 0 / 0 / 3 | 6 / 0 / 0 / 0 | 3 / 0 / 0 / 3 | 6 / 0 / 0 / 0 | 0 / 5 / 1 / 0 | 2 / 3 / 1 / 0 | 5 / 1 / 0 / 0 |
| All | 48 | 7 / 4 / 34 / 3 | 18 / 24 / 6 / 0 | 7 / 4 / 34 / 3 | 17 / 25 / 6 / 0 | 0 / 31 / 15 / 2 | 30 / 7 / 11 / 0 | 7 / 6 / 35 / 0 |

## Shock 1.2%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 15 | 3 / 3 / 9 / 0 | 8 / 7 / 0 / 0 | 3 / 3 / 9 / 0 | 7 / 8 / 0 / 0 | 0 / 0 / 3 / 12 | 15 / 0 / 0 / 0 | 3 / 2 / 10 / 0 |
| matching rule | 4 | 1 / 2 / 0 / 1 | 3 / 0 / 0 / 1 | 1 / 2 / 0 / 1 | 3 / 0 / 0 / 1 | 0 / 0 / 0 / 4 | 3 / 0 / 0 / 1 | 1 / 2 / 0 / 1 |
| arbitrage | 5 | 0 / 3 / 2 / 0 | 3 / 0 / 2 / 0 | 0 / 3 / 2 / 0 | 3 / 0 / 2 / 0 | 0 / 0 / 0 / 5 | 3 / 0 / 2 / 0 | 0 / 2 / 3 / 0 |
| reference price | 11 | 6 / 2 / 3 / 0 | 8 / 1 / 2 / 0 | 6 / 2 / 3 / 0 | 8 / 1 / 2 / 0 | 0 / 0 / 0 / 11 | 3 / 0 / 8 / 0 | 5 / 3 / 3 / 0 |
| provider rules | 7 | 1 / 1 / 5 / 0 | 3 / 4 / 0 / 0 | 1 / 1 / 5 / 0 | 3 / 4 / 0 / 0 | 0 / 0 / 0 / 7 | 6 / 1 / 0 / 0 | 0 / 1 / 6 / 0 |
| market assumptions | 11 | 4 / 6 / 1 / 0 | 11 / 0 / 0 / 0 | 4 / 6 / 1 / 0 | 11 / 0 / 0 / 0 | 0 / 0 / 2 / 9 | 11 / 0 / 0 / 0 | 1 / 9 / 1 / 0 |
| fees | 6 | 3 / 0 / 0 / 3 | 6 / 0 / 0 / 0 | 3 / 0 / 0 / 3 | 6 / 0 / 0 / 0 | 0 / 0 / 0 / 6 | 4 / 2 / 0 / 0 | 6 / 0 / 0 / 0 |
| All | 59 | 18 / 17 / 20 / 4 | 42 / 12 / 4 / 1 | 18 / 17 / 20 / 4 | 41 / 13 / 4 / 1 | 0 / 0 / 5 / 54 | 45 / 3 / 10 / 1 | 16 / 19 / 23 / 1 |

## Shock 5.0%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 1 / 4 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 2 / 7 / 2 | 0 / 1 / 10 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 3 / 0 / 3 / 0 | 0 / 3 / 3 / 0 | 3 / 0 / 3 / 0 | 0 / 0 / 6 / 0 | 0 / 5 / 1 / 0 | 0 / 0 / 6 / 0 | 0 / 3 / 3 / 0 |
| All | 22 | 3 / 0 / 19 / 0 | 0 / 3 / 19 / 0 | 3 / 0 / 19 / 0 | 0 / 0 / 22 / 0 | 0 / 8 / 12 / 2 | 0 / 1 / 21 / 0 | 0 / 3 / 19 / 0 |

## Shock 5.0%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 0 / 5 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 |
| reference price | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 1 / 0 / 10 / 0 | 0 / 0 / 0 / 11 | 0 / 2 / 9 / 0 | 0 / 1 / 10 / 0 |
| fees | 6 | 6 / 0 / 0 / 0 | 2 / 1 / 3 / 0 | 6 / 0 / 0 / 0 | 0 / 0 / 6 / 0 | 0 / 0 / 0 / 6 | 0 / 0 / 6 / 0 | 2 / 1 / 3 / 0 |
| All | 22 | 6 / 0 / 16 / 0 | 2 / 1 / 19 / 0 | 6 / 0 / 16 / 0 | 1 / 0 / 21 / 0 | 0 / 0 / 0 / 22 | 0 / 2 / 20 / 0 | 2 / 2 / 18 / 0 |

## Shock 14.4%, pool against the quoter

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 3 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 | 0 / 3 / 0 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| matching rule | 5 | 1 / 0 / 3 / 1 | 0 / 1 / 3 / 1 | 1 / 0 / 3 / 1 | 1 / 0 / 3 / 1 | 1 / 3 / 0 / 1 | 0 / 1 / 3 / 1 | 1 / 0 / 3 / 1 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 0 / 1 / 4 / 0 | 0 / 0 / 5 / 0 | 0 / 0 / 5 / 0 | 1 / 1 / 3 / 0 | 1 / 0 / 4 / 0 | 1 / 0 / 4 / 0 |
| reference price | 11 | 0 / 0 / 11 / 0 | 0 / 5 / 6 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 5 / 2 / 4 / 0 | 0 / 0 / 11 / 0 | 1 / 4 / 6 / 0 |
| provider rules | 7 | 0 / 0 / 5 / 2 | 0 / 0 / 5 / 2 | 0 / 0 / 5 / 2 | 2 / 0 / 5 / 0 | 0 / 5 / 1 / 1 | 0 / 1 / 5 / 1 | 1 / 1 / 5 / 0 |
| market assumptions | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 5 / 5 / 0 / 1 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 2 / 1 / 3 / 0 | 0 / 2 / 4 / 0 | 0 / 3 / 3 / 0 | 0 / 0 / 6 / 0 | 1 / 5 / 0 / 0 | 0 / 0 / 6 / 0 | 2 / 0 / 4 / 0 |
| All | 48 | 3 / 1 / 41 / 3 | 0 / 9 / 36 / 3 | 1 / 3 / 41 / 3 | 3 / 0 / 44 / 1 | 13 / 24 / 8 / 3 | 1 / 2 / 43 / 2 | 6 / 5 / 36 / 1 |

## Shock 14.4%, pool against the ladder

| Group | Settings | 1, 2 units | 1, 20 units | 1b, 2 units | 1b, 20 units | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| order book display | 15 | 0 / 0 / 15 / 0 | 0 / 2 / 13 / 0 | 0 / 0 / 15 / 0 | 3 / 0 / 12 / 0 | 0 / 12 / 2 / 1 | 0 / 1 / 14 / 0 | 1 / 1 / 13 / 0 |
| matching rule | 4 | 1 / 0 / 2 / 1 | 1 / 0 / 2 / 1 | 1 / 0 / 2 / 1 | 2 / 0 / 1 / 1 | 0 / 2 / 0 / 2 | 0 / 1 / 2 / 1 | 1 / 0 / 2 / 1 |
| arbitrage | 5 | 0 / 0 / 5 / 0 | 1 / 0 / 4 / 0 | 0 / 0 / 5 / 0 | 2 / 1 / 2 / 0 | 0 / 2 / 3 / 0 | 1 / 0 / 4 / 0 | 1 / 0 / 4 / 0 |
| reference price | 11 | 0 / 0 / 11 / 0 | 0 / 5 / 6 / 0 | 0 / 0 / 11 / 0 | 6 / 3 / 2 / 0 | 0 / 6 / 5 / 0 | 0 / 3 / 8 / 0 | 2 / 3 / 6 / 0 |
| provider rules | 7 | 0 / 0 / 5 / 2 | 0 / 0 / 5 / 2 | 0 / 0 / 5 / 2 | 2 / 4 / 1 / 0 | 0 / 3 / 3 / 1 | 0 / 1 / 5 / 1 | 1 / 1 / 5 / 0 |
| market assumptions | 11 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 | 3 / 7 / 1 / 0 | 1 / 9 / 0 / 1 | 0 / 0 / 11 / 0 | 0 / 0 / 11 / 0 |
| fees | 6 | 2 / 1 / 3 / 0 | 0 / 2 / 4 / 0 | 0 / 3 / 3 / 0 | 1 / 5 / 0 / 0 | 0 / 5 / 1 / 0 | 0 / 0 / 6 / 0 | 2 / 0 / 4 / 0 |
| All | 59 | 3 / 1 / 52 / 3 | 2 / 9 / 45 / 3 | 1 / 3 / 52 / 3 | 19 / 20 / 19 / 1 | 1 / 39 / 14 / 5 | 1 / 6 / 50 / 2 | 8 / 5 / 45 / 1 |

