"""Effect of each parameter on the calm quoted spread.

    python replication/tables/design/spread_parameters.py EUR/USD=identify_usd.json EUR/CHF=identify_chf.json > spread_parameters.md     (output of main identify)
"""
import json, sys
N = [('price_vol_scale','Latent price volatility'),('n_fast_lp','Non-bank providers, count'),('fast_lp_vol_multiple','Non-bank volatility loading'),('price_tick','Quoting increment'),
 ('mm_stale_touch_ratio','Dealer staleness tolerance'),('fast_lp_base_withdraw_prob','Non-bank absence rate'),('fast_lp_base_spread_bps','Non-bank quote constant'),('mm_d0_base','Dealer depth constant'),
 ('n_mm','Dealers, count'),('mm_alpha1','Dealer volatility loading'),('mm_alpha0_base','Dealer quote constant')]
print('# Calm mean quoted spread when one parameter moves\n\nDevelopment seeds 42 to 73, no shock, 1,000 periods. Medians over 32 seeds in basis points with 95 per cent bootstrap intervals. Each parameter is halved and doubled, the two counts move by one. \\* the interval does not meet that of the baseline, x outside the acceptance band.\n')
for a in sys.argv[1:]:
    p, f = a.split('='); d = json.load(open(f)); b = d['target_range']; ci = d['baseline_quoted_spread_mean_bps_ci']
    print(f"## {p}\n\nBaseline {d['baseline_quoted_spread_mean_bps']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}], acceptance band [{b['low']:.2f}, {b['high']:.2f}]. {d['perturbations_outside_band']} of {d['perturbations_total']} moves leave the band, {d['perturbations_with_resolved_shift']} move the spread beyond the intervals.\n\n| Parameter | Calibrated | Lower | Higher |\n|---|---|---|---|")
    R = {(r['parameter'], r['perturbed_value'] > r['calibrated_value']): r for r in d['perturbations']}
    for k, name in N:
        c = []
        for up in (False, True):
            r = R.get((k, up))
            c.append('no move, value is zero' if r is None else f"{r['quoted_spread_mean_bps']:.3f} [{r['quoted_spread_mean_bps_ci'][0]:.3f}, {r['quoted_spread_mean_bps_ci'][1]:.3f}]" + (' \\*' if r['shift_resolved'] else '') + ('' if r['inside_band'] else ' x'))
        v = next((r['calibrated_value'] for r in d['perturbations'] if r['parameter'] == k), 0)
        print(f'| {name} | {v:g} | {c[0]} | {c[1]} |')
    print()
