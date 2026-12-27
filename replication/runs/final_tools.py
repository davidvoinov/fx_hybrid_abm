"""Order flow by size, participation, providers, cost by trade size, fees and severity on the final seeds.

    python replication/runs/final_tools.py OUTDIR [flow participation figures sweeps] --seeds 40042 300 --workers 4

Runs flow_selection.py, participation_grid.py and figure_data.py of tools/robustness. Every simulation goes through
a store on disk, so a stopped run continues where it ended. The part figures leaves out the sweeps over fees and
severity, the part sweeps adds them. figure_data.py has no option for the first seed, so its seeds are moved here,
and its paths by arm are left out, since final_panel.py records them.
"""
import argparse, builtins, json, os, sys
from pathlib import Path
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multiprocessing import Pool
import tools.robustness.flow_selection as F, tools.robustness.participation_grid as P, tools.robustness.figure_data as G

PARTS = ['flow', 'participation', 'figures', 'sweeps']
OUT, WORK = None, 1       # set below, used by the parent process alone

def _call(a):
    fn, task = a
    for attempt in (1, 2):
        try: return json.dumps(task), fn(task), None
        except Exception as e: err = repr(e)
    return json.dumps(task), None, err

class Store:
    """Stands in for the process pool of a tool and keeps every finished simulation."""
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, fn, tasks, chunksize=1):
        tasks = list(tasks); path = f'{OUT}/{fn.__module__.split(".")[-1]}{fn.__name__}.jsonl'; have = {}
        if os.path.exists(path):
            for l in open(path):
                r = json.loads(l)
                if r['error'] is None: have[r['task']] = r['value']
        todo = [t for t in tasks if json.dumps(t) not in have]
        print(fn.__name__, len(tasks), 'runs,', len(todo), 'to do', flush=True); bad = []
        if todo:
            with Pool(WORK) as p, open(path, 'a') as f:
                for k, v, e in p.imap_unordered(_call, [(fn, t) for t in todo], chunksize=2):
                    f.write(json.dumps(dict(task=k, value=v, error=e)) + '\n'); f.flush()
                    if e is None: have[k] = json.loads(json.dumps(v))
                    else: bad.append((k, e))
        if bad: raise SystemExit(f'{len(bad)} runs failed twice: {bad[:5]}')
        return [have[json.dumps(t)] for t in tasks]

def tool(mod, argv):
    sys.argv = [mod.__name__] + argv; mod.main()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('parts', nargs='*', default=[], help='default: all four')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    a = parser.parse_args(); OUT, WORK, (S0, N), parts = os.path.abspath(a.output), a.workers, a.seeds, a.parts or PARTS
    if set(parts) - set(PARTS): parser.error('parts are ' + ', '.join(PARTS))
    os.makedirs(OUT, exist_ok=True)
    F.ProcPool = G.ProcPool = P.ProcessPoolExecutor = Store
    if 'flow' in parts: tool(F, ['--seed-start', str(S0), '--seed-count', str(N), '--output', f'{OUT}/flow_selection.json'])
    if 'participation' in parts: tool(P, ['--seed-start', str(S0), '--seeds', str(N), '--output', f'{OUT}/participation_grid.json'])
    if 'figures' in parts or 'sweeps' in parts:
        # main() asks for seeds 42 to 42 + N, every other range is left alone
        G.range = lambda *a: builtins.range(S0, S0 + N) if a == (42, 42 + N) else builtins.range(*a)
        G.PATH_ARMS = ()
        if 'sweeps' not in parts: G.FEE_GRID = G.SEVERITY_GRID = ()
        tool(G, ['--seeds', str(N), '--output', f'{OUT}/figure_data.json'])
