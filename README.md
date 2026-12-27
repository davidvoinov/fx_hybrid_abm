# FX hybrid market model

An agent based model of a foreign exchange market in which dealers may stop
quoting under stress. It compares designs of a standing liquidity facility that
start with the same capital and stay open through a crisis.

The market has an order book with dealers, fast providers and customers, and
the option of an automated pool beside it. One period stands for one second.
Dealers leave and return in response to their losses, inventories, funding
conditions and the state of the market.

## Two branches, two currency pairs

| Branch | Pair | Episode | Fall in the latent price |
|---|---|---|---|
| `eur_usd` | EUR/USD | dash for cash, March 2020 | 1.2 per cent |
| `eur_chf` | EUR/CHF | removal of the Swiss franc floor, 15 January 2015 | 14.4 per cent |

The equations are the same on both branches. These settings differ:

| Setting | EUR/USD | EUR/CHF |
|---|---|---|
| Price grid, basis points | 0.0909 | 0.0833 |
| Volatility of the latent price, per cent a year | 6.00 | 3.36 |
| Cost of capital, per cent a year | about 3 | 0 |
| Fast providers | 2 | 1 |
| Share of time a fast provider is absent when calm | 0 | 0.65 |
| Share of book liquidity removed in the episode | 0.55 | 0.65 |
| Withdrawal threshold, first dealer | 0.70 | 4.15 |
| Withdrawal threshold, core dealer | 3.50 | 6.95 |
| Matched round trip price of the quoter and the ladder, basis points | 2.3212 | 2.3019 |

Every value and its source is recorded in `calibration/primary_model.json`
under `calibration_notes`. The settings of an episode are in the presets of
`main.py`.

## The designs

| Name in the code | Design |
|---|---|
| `none` | dealers only, the control |
| `reserve` | a pool that sets its price from its reserves |
| `reserve_frozen` | the same pool with the capital of its providers held in place |
| `dealer_of_last_resort` | a quoter obliged to show one fixed spread |
| `passive_book` | a passive ladder of limit orders |
| `reallocation` | a smaller pool funded with capital taken from the dealers |

The pool, the quoter and the ladder open with the same capital, 952,002 quote
units, and the same round trip price before the shock.

## Setup

Tested with Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the model

Every default comes from `calibration/primary_model.json`. Results are written
to `output/`, which is not versioned, because every run can be repeated from
its seed.

```bash
python -m main                      # the list of commands
python -m main config               # the calibrated configuration
python -m main run --preset dash_for_cash_2020 --seed 42       # EUR/USD
python -m main run --preset snb_floor_removal_2015 --seed 42   # EUR/CHF
python -m main arms                 # comparison of the designs
python -m main welfare --arm reserve --seeds 300
python -m main selection            # how prices move after a fill, by venue
python -m main identify             # what moves the calm quoted spread
python -m main participation        # how much crisis a provider can cover
python -m main calibrate            # the parameter search
```

One run takes a few seconds. The comparison of the designs uses 300 seeds by
default, and `--seed-count 4` gives a quick first look.

Variations of the design, such as another fee rule, another rule for the
capital, limits on arbitrage or a delayed reference price, use one runner:

```bash
python tools/robustness/design_variations.py --arms none reserve \
    --windows 150 600 --seed-count 20 \
    --set amm_arbitrage=limited amm_arbitrage_share=0.25 \
    --output output/arbitrage_limited.json
```

`python -m main figures` redraws the figures from the files that the commands
above and `tools/robustness/figure_data.py` have written, and saves them in
`output/figures/`.

## Seeds and acceptance

A version of the model is accepted when it meets published statistics of the
market, listed in `calibration/primary_model_targets.json`, on seeds that were
not used to set it. Bands, seeds and the history of the versions are in
`calibration/final_protocol.json`.

| Block | Seeds | Use |
|---|---|---|
| Development | 42 to 341 | calibration, design choices, robustness runs |
| Holdout | 50042 to 50341 | acceptance of the current version, drawn once |
| Final block | 40042 to 40341 | comparison of the designs, drawn once |

The blocks from 10042, 20042 and 30042 tested earlier versions and are retired.

```bash
python -m main accept --protocol calibration/final_protocol.json \
    --protocol-phase development --workers 4
```

## Tests

```bash
python -m pytest tests
```

The tests also check that the model code still matches the signature under
which the final block was run. A change to a model file or to a calibrated
value changes the signature, and a new acceptance run is then needed.

## Folders

| Folder | Content |
|---|---|
| `AgentBasedModel/` | the model: agents, venues, environment, simulator, metrics, plots |
| `calibration/` | calibrated values, targets, the acceptance protocol and its runner |
| `tools/robustness/` | the runners behind the commands and the robustness checks |
| `replication/` | the runs of the paper and their full result tables, with a guide in its README |
| `tests/` | the test suite and the regression baseline |
