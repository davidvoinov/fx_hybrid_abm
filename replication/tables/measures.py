"""Measures of customer saving and of provider loss, read from the rows of runs/final_panel.py."""
import collections, json
import numpy as np

FALLS = ('1.2', '2.5', '5.0', '7.5', '10.0', '14.4')
MAIN = ('none', 'reserve', 'reserve_frozen', 'dealer_of_last_resort', 'passive_book')
f = lambda v: np.array([np.nan if x is None else x for x in v], float)
size = lambda q: 0 if q <= 5 else 1 if q <= 20 else 2
pair_of = lambda path: 'EUR/USD' if 'usd' in path.split('/')[-1] else 'EUR/CHF'

def rt(on, off, k):
    """Half the fall in the best round trip over the seconds in which both arms quote."""
    a, z = f(on[k]), f(off[k]); m = np.isfinite(a) & np.isfinite(z); return np.mean(z[m] - a[m]) / 2 if m.any() else np.nan

def rtfill(on, off, k):
    """The same with an empty second charged the highest round trip quoted in that seed by either arm."""
    a, z = f(on[k]), f(off[k]); top = np.nanmax(np.r_[a, z]) if np.isfinite(np.r_[a, z]).any() else np.nan
    return np.mean(np.where(np.isfinite(z), z, top) - np.where(np.isfinite(a), a, top)) / 2

def cells(r, fair):
    c = {}
    for t, side, q, px, mid, latent, venue in r['trades']:
        p = latent if fair else mid
        if p is None or not np.isfinite(p): continue
        k = (size(q), side, t // 30) if fair else size(q); n, s = c.get(k, (0., 0.)); c[k] = (n + q * latent, s + q * latent * side * (px - p) / p * 1e4)
    return c

def real(on, off, fair):
    """Fall in the cost of customer trades, against the latent price (fair) or the mid of the book of each arm."""
    a, z = cells(on, fair), cells(off, fair); n = b = 0.
    for k in a:
        if k in z: m = min(a[k][0], z[k][0]); n += m; b += m * (z[k][1] / z[k][0] - a[k][1] / a[k][0])
    return b / n if n else np.nan

def timed(on, off):
    """Half the fall in the round trip at the times and sizes customers traded without a facility."""
    n = b = 0.
    for t, side, q, px, mid, latent, venue in off['trades']:
        k = 'rt2' if q <= 5 else 'rt20'; a, z = on[k][t], off[k][t]
        if a is None or z is None: continue
        n += q * latent; b += q * latent * (z - a) / 2
    return b / n if n else np.nan

def window(r, w):
    """Quotes, trades and loss of one row in the seconds 0-150, 150-600 or 0-600 after the shock."""
    a, late, first = {}, w != '0-150', w != '150-600'
    for k in ('rt2', 'rt20', 'trades'): a[k] = (r[k] if first else []) + (r['late_' + k] if late else [])
    if w == '150-600': a['trades'] = [[t[0] - 150] + t[1:] for t in a['trades']]
    x, s = r['window'], r['split']
    if r['arm'] == 'none': s, rest = {}, 0.
    else: rest = r['late']['result']
    short = x['book_facility_result'] if x['book_facility_result'] is not None else (x['lp_fees'] or 0) - (x['lp_lvr'] or 0)
    if s:        # the pool, whose late window has no opening value once it is empty
        res = {n: sum(s[n]['fees'].values()) - sum(s[n]['loss'].values()) for n in s}; rest = res['600'] - res['150']
    a['loss'] = -((short if first else 0) + (rest if late else 0)); return a

def loss(w):
    """Provider loss of the crisis window."""
    return -(w['book_facility_result'] if w['book_facility_result'] is not None else (w['lp_fees'] or 0) - (w['lp_lvr'] or 0))

def rows(path, arms=None, falls=None):
    """Rows of a run file without errors, optionally for some arms and falls. The head of the line is read first to save time."""
    for l in open(path):
        head = l[:90]
        if falls and not any(f'_{x}"' in head for x in falls): continue
        if arms and not any(f'"arm": "{a}"' in head for a in arms): continue
        r = json.loads(l)
        if 'error' not in r: yield r

def panel(path, arms=None):
    """All rows of a run file by fall, arm and seed, with arrays in place of lists."""
    D = {}
    for r in rows(path, arms):
        for k in ('rt2', 'rt20', 'rt1000', 'gap', 'late_rt2', 'late_rt20', 'late_gap', 'path_before'): r[k] = f(r[k])
        for k in ('trades', 'late_trades'): r[k] = np.array(r[k], float).reshape(-1, 7)
        D[r['cfg'].split('_')[1], r['arm'], r['seed']] = r
    return D
