#!/bin/bash
# All simulations behind the tables, for the pair of the checked out branch.
#
#     bash replication/simulations.sh RESULTS [WORKERS]
#
# Run it once on eur_usd and once on eur_chf with the same RESULTS folder. A stopped run continues where it ended.
set -e
[ -n "$1" ] || { sed -n 2,6p "$0"; exit 1; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=${2:-4}; cd "$(dirname "$0")/.."; RUNS=replication/runs
P=$(python -c "from tools.robustness.facility_arms import PRESET; print('chf' if PRESET.startswith('snb') else 'usd')")
FINAL="--seeds 40042 300 --workers $W"; DEVELOPMENT="--seeds 42 100 --workers $W"
MAIN="none reserve dealer_of_last_resort passive_book"

# final block
python $RUNS/final_panel.py $OUT/panel_$P.jsonl fall_1.2 fall_14.4 fall_2.5 fall_5.0 fall_7.5 fall_10.0 $FINAL
python $RUNS/final_panel.py $OUT/impact_$P.jsonl fall_1.2 fall_14.4 $FINAL --impact 0.04 --arms $MAIN pool_x0.125 pool_x0.25 pool_x0.5 ladder_d12 ladder_d25 ladder_d60
python $RUNS/final_panel.py $OUT/impactmid_$P.jsonl fall_5.0 fall_2.5 fall_7.5 fall_10.0 $FINAL --impact 0.04 --arms $MAIN
[ $P = usd ] && EPISODE=fall_1.2 || EPISODE=fall_14.4
python $RUNS/final_panel.py $OUT/venue_$P.jsonl $EPISODE $FINAL --venues --arms $MAIN reserve_frozen
python $RUNS/final_tools.py $OUT/tools_$P $FINAL

# development seeds
if [ $P = usd ]; then
  python $RUNS/fee_frontier.py $OUT/frontier.jsonl $FINAL
  python $RUNS/dealer_inventories.py $OUT/inventories.pickle $DEVELOPMENT
  python $RUNS/final_panel.py $OUT/settings_usd.jsonl usd_14.4 usd_14.4+thr usd_14.4+thrcore usd_14.4+lp usd_14.4+liq usd_14.4+grid usd_14.4+match usd_14.4+opp usd_14.4+all $DEVELOPMENT --arms $MAIN reserve_frozen
else
  python $RUNS/final_panel.py $OUT/volatility_chf.jsonl vol171_1.2 vol171_2.5 vol171_5.0 vol171_7.5 vol171_10.0 vol171_14.4 $DEVELOPMENT --arms $MAIN reserve_frozen
fi
DESIGNS="base display match arbitrage reference providers market fees grid route calm price"; [ $P = usd ] && DESIGNS="$DESIGNS mid"
python $RUNS/design_runs.py $OUT/runs_$P.jsonl $DESIGNS $DEVELOPMENT
python $RUNS/calm_moments.py $OUT/moments_$P $DEVELOPMENT
python tools/robustness/spread_identification.py --seeds 32 --seed-start 42 --workers $W --output $OUT/identify_$P.json
for i in 0 0.04; do python $RUNS/dealer_push.py $OUT/push_${P}_$i.jsonl $DEVELOPMENT --impact $i; done
