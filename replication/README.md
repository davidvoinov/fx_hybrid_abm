# Replication of the tables

This folder holds the runs behind the results of the paper and the scripts
that turn them into tables. It is the same on both branches. A run
uses the currency pair of the branch that is checked out, so each pair is
simulated on its own branch and the tables are built once from both.

```bash
git worktree add ../fx_chf eur_chf
bash replication/simulations.sh ../results                     # on eur_usd
(cd ../fx_chf && bash replication/simulations.sh ../results)   # on eur_chf
bash replication/tables.sh ../results
```

One market takes about four seconds and there are about 150,000 of them, so
the full set needs around two days on four cores. The tables need 15 GB of
memory. A stopped run continues where it ended. For a quick look, every script in `runs/`
takes `--seeds FIRST COUNT`, and `--help` lists the other options.

Medians are the same in every repetition. The last digit of an interval can
change, because the draws of the bootstrap depend on the order in which the
runs finish.

## Runs

| Script in `runs/` | Content | Seeds |
|---|---|---|
| `final_panel.py` | all designs after six sizes of the fall, with and without a price impact, one group of settings at a time | 40042 to 40341, 42 to 141 |
| `final_tools.py` | order flow, participation, providers, cost by trade size, fees and severity | 40042 to 40341 |
| `fee_frontier.py` | result of the pool by fee, on the matched capital | 40042 to 40341 |
| `design_runs.py` | display, matching rules, arbitrage, reference price, providers, dealers, routing, fees, quoted price, no shock | 42 to 141 |
| `calm_moments.py` | moments of the calm market | 42 to 141 |
| `dealer_push.py` | a trader who pushes the dealer price and sells to the pool | 42 to 141 |
| `dealer_inventories.py` | inventories of the dealers by their own client flow | 42 to 141 |

## Tables and results

The folder `results/` holds the tables of the full set of runs, so they can be
read without running anything. The names are those that `tables.sh` writes.
The runs themselves are too large for the repository.

| Content | File in `results/` | Script in `tables/` |
|---|---|---|
| loss and saving by size of the fall, pool against both order book arms in all readings, other ways to measure the saving, state of the dealer book, effect of each facility, earnings, euros, large trades | `final_tables.md` | `final_tables.py`, `article_tables.py` |
| every ratio, loss and saving of the final block | `tables_usd.csv`, `tables_chf.csv`, with a price impact `impact_tables_*.csv` and `impactmid_tables_*.csv` | `panel_tables.py` |
| every other number of the final block by design and fall | `facts.json` | `episode_facts.py` |
| cheaper design in all readings | `claims.txt` | `claims.py` |
| saving of a ladder that loses as much as the pool | `equal_*.txt` | `equal_loss.py` |
| pool with its capital held in place | `held.txt` | `held_capital.py` |
| seconds without a quote, quotes by window, recovery | `empty_seconds.txt`, `quotes_by_window.txt`, `recovery_*.txt` | same names |
| one group of settings at a time, lower volatility | `settings.md`, `settings_usd.csv`, `volatility_chf.csv` | `settings_tables.py` |
| 150, 600 and 1,800 seconds | `horizons.md`, `horizons.csv` | `design/horizons.py` |
| display, matching, arbitrage, reference price, providers, dealers, fees | `usd_150.md`, `chf_150.md` and the same for 600 and 1,800 seconds, every column in the csv files | `design/analyse.py`, `design/group_tables.py` |
| count of settings by ranking | `verdicts_*.md` | `design/verdicts.py` |
| quoted price of the quoter and the ladder | `quoted_price.md` | `design/quoted_price.py` |
| loss by counterparty | `loss_split_150.md`, `loss_split_600.md` | `design/loss_split.py` |
| calm market, capital that leaves the pool, routing | `calm.md`, `routing.md` | `design/calm.py`, `design/routing.py` |
| dealer thresholds against the size of the fall | `thresholds.md` | `design/thresholds.py` |
| moments of the calm market | `calm_moments.md`, `calm_moments.csv` | `design/calm_moments.py` |
| calm quoted spread by parameter | `spread_parameters.md` | `design/spread_parameters.py` |
| push of the dealer price | `dealer_push.txt` | `dealer_push.py` |
| inventories of the dealers | `dealer_inventories.txt` | `dealer_inventories.py` |
| order flow, participation, providers over time, cost by trade size, fees and severity | `tools_usd/`, `tools_chf/` | `runs/final_tools.py` |

The acceptance targets come from `python -m main accept`.

The tables of the design runs number the ways to measure the saving. 1 is the
round trip on one venue in the seconds with a quote, 1b charges the other
seconds the highest round trip of the seed. 2 uses the trades of the customers
at the latent price, 3 the same trades at the mid of the dealer book, 4 the
round trip at the times and sizes of these trades. Losses are in quote units of
EUR 10,000, trade sizes in units of EUR 1 million. Brackets hold 95 per cent
intervals. The pool is the arm `reserve`, with its capital held in place
`reserve_frozen`, the obliged quoter `dealer_of_last_resort` and the passive
ladder `passive_book`.

In `dealer_inventories.txt` the three columns are runs with no client flow, with
the calibrated flow and with four times that flow, followed by the differences
to the first column.

A cheaper design is named by the rule in `tables/claims.py`, which writes `claims.txt`. The saving
of a ladder with the same loss as the pool comes from `tables/equal_loss.py`,
the recovery of the round trip from `tables/recovery.py`, and the count of
settings by ranking from `tables/design/verdicts.py`.
