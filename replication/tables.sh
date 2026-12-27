#!/bin/bash
# All tables from the simulations of both pairs.
#
#     bash replication/tables.sh RESULTS
#
# Run it once, after simulations.sh has filled RESULTS on both branches.
set -e
[ -n "$1" ] || { sed -n 2,6p "$0"; exit 1; }
export RESULTS=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; T=replication/tables; D=$T/design; R=$RESULTS

# final block
for p in usd chf; do
  for k in "" impact_ impactmid_; do f=${k%_}; python $T/panel_tables.py $R/${f:-panel}_$p.jsonl $R/${k}tables_$p.csv > $R/${k}tables_$p.txt; done
  for w in 150 600; do for v in plain:panel impact:impact; do
    python $T/equal_loss.py $R/${v#*:}_$p.jsonl --window 0-$w > $R/equal_out_${v%:*}_${p}_$w.txt
    python $T/equal_loss.py $R/${v#*:}_$p.jsonl --window 0-$w --filled > $R/equal_charged_${v%:*}_${p}_$w.txt
  done; done
done
python $T/claims.py $R/tables_usd.csv,$R/impact_tables_usd.csv,$R/impactmid_tables_usd.csv $R/tables_chf.csv,$R/impact_tables_chf.csv,$R/impactmid_tables_chf.csv > $R/claims.txt
python $T/held_capital.py $R/panel_usd.jsonl $R/panel_chf.jsonl > $R/held.txt
python $T/quotes_by_window.py $R/panel_usd.jsonl $R/panel_chf.jsonl > $R/quotes_by_window.txt
python $T/empty_seconds.py $R/panel_usd.jsonl $R/panel_chf.jsonl > $R/empty_seconds.txt
python $T/recovery.py $R/panel_usd.jsonl fall_1.2 $R/venue_usd.jsonl > $R/recovery_usd.txt
python $T/recovery.py $R/panel_chf.jsonl fall_14.4 $R/venue_chf.jsonl > $R/recovery_chf.txt
python $T/episode_facts.py $R/panel_usd.jsonl $R/panel_chf.jsonl $R/facts.json
python $T/final_tables.py > $R/final_tables.md

# one group of settings at a time
for f in settings_usd volatility_chf; do python $T/panel_tables.py $R/$f.jsonl $R/$f.csv > $R/$f.txt; done
python $T/settings_tables.py $R/settings_usd.jsonl $R/settings_usd.csv $R/volatility_chf.csv $R/tables_chf.csv > $R/settings.md

# design runs
for p in usd chf; do
  [ $p = usd ] && n=EUR/USD || n=EUR/CHF
  for w in 150 600 1800; do
    python $D/analyse.py $R/runs_$p.jsonl $R/${p}_$w.csv $w > $R/${p}_$w.txt
    python $D/group_tables.py $R/${p}_$w.csv "$n, $w seconds after the shock" > $R/${p}_$w.md
    python $D/verdicts.py $R/${p}_$w.csv "$n, $w seconds after the shock" > $R/verdicts_${p}_$w.md
  done
done
USD=EUR/USD=$R/usd_150.csv,$R/usd_600.csv; CHF=EUR/CHF=$R/chf_150.csv,$R/chf_600.csv; RUNS="EUR/USD=$R/runs_usd.jsonl EUR/CHF=$R/runs_chf.jsonl"
python $D/thresholds.py $USD $CHF > $R/thresholds.md
python $D/quoted_price.py $USD=2.3212 $CHF=2.3019 > $R/quoted_price.md
python $D/routing.py $USD $CHF > $R/routing.md
python $D/calm.py $RUNS > $R/calm.md
for w in 150 600; do python $D/loss_split.py $w $RUNS > $R/loss_split_$w.md; done
python $D/horizons.py $RUNS $R/horizons.csv > $R/horizons.md
python $D/calm_moments.py EUR/USD=$R/moments_usd/moments.jsonl EUR/CHF=$R/moments_chf/moments.jsonl $R/calm_moments.csv > $R/calm_moments.md
python $D/spread_parameters.py EUR/USD=$R/identify_usd.json EUR/CHF=$R/identify_chf.json > $R/spread_parameters.md
python $T/dealer_push.py $R/push_usd_0.jsonl $R/push_chf_0.jsonl $R/push_usd_0.04.jsonl $R/push_chf_0.04.jsonl > $R/dealer_push.txt
python $T/dealer_inventories.py $R/inventories.pickle > $R/dealer_inventories.txt
