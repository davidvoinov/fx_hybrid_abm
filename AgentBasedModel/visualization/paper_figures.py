"""Every figure the manuscript carries, drawn from the stored panels.

One module, one style, one source of numbers. Each function reads an artifact
written by a runner and returns the path it drew to, so a figure in the paper
can always be traced to the panel and the signature behind it.

The style follows the artwork instructions of the publisher. Every figure is
drawn at its printed width of 140 mm, the one and a half column size, so the
lettering set here is the lettering the reader sees and none of it falls below
the 7 pt floor. The face is Times New Roman, embedded as TrueType, and the
colours are a set of five that a reader with impaired colour vision can still
separate and which every figure pairs with a marker or a dash so that identity
never rests on colour alone.
"""
from __future__ import annotations

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
FIGURES = os.path.join(ROOT, 'EconMod', 'figures')

ARM_LABEL = {
    'none': 'Dealer only',
    'reserve': 'Reserve priced pool',
    'reserve_frozen': 'Pool, capital held',
    'dealer_of_last_resort': 'Obliged quoter',
    'passive_book': 'Passive ladder',
}
CHANNEL_LABEL = {
    'committed_quoting': 'Committed quoting',
    'pricing_schedule': 'Pricing schedule',
    'capital_flight': 'Flight of provider capital',
}
# Five colours that separate for the colour blind. In grayscale the markers
# and dashes help to tell them apart. One assignment for every figure, so a
# reader who learns the arms on one plot reads them on the rest without
# looking again at a legend.
CONTROL = '#111111'      # near black, the dealer only market
POOL = '#1B459C'         # dark blue, the reserve priced pool
POOL_FROZEN = '#5E9BE0'  # light blue, the same pool with its capital held
QUOTER = '#3A7D1A'       # dark green, the obliged quoter
LADDER = '#86B92F'       # light green, the passive ladder
INK = '#1a1a1a'          # text, neutral marks and the estimates of a contrast
RULE = '#9a9a9a'         # zero lines and reference rays, recessive

ARM_COLOUR = {
    'none': CONTROL,
    'reserve': POOL,
    'reserve_frozen': POOL_FROZEN,
    'dealer_of_last_resort': QUOTER,
    'passive_book': LADDER,
}
ARM_DASH = {
    'none': (),
    'reserve': (),
    'reserve_frozen': (1.2, 1.6),
    'dealer_of_last_resort': (5, 1.8),
    'passive_book': (5, 1.8, 1.2, 1.8),
}
ARM_MARKER = {
    'none': 's', 'reserve': 'o', 'reserve_frozen': 'D',
    'dealer_of_last_resort': '^', 'passive_book': 'v',
}

MM = 1 / 25.4
# The one and a half column size of the publisher, 140 mm, which also sits
# inside the 164.6 mm text block of the single column template unscaled.
WIDTH = 140 * MM
TEXT_PT = 8.0
SMALL_PT = 7.0


def use_journal_style() -> None:
    """Times at its printed size, TrueType embedding, two spines, no grid."""
    plt.style.use('default')
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
        # Mathematics in the same face as the text, so no figure carries a
        # second font that a production system might substitute.
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'axes.unicode_minus': True,
        # Type 3 fonts are bitmaps to some production systems and are
        # refused by others. Type 42 embeds the TrueType outlines.
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': TEXT_PT,
        'axes.titlesize': TEXT_PT,
        'axes.labelsize': TEXT_PT,
        'xtick.labelsize': TEXT_PT,
        'ytick.labelsize': TEXT_PT,
        'legend.fontsize': TEXT_PT,
        'axes.titlelocation': 'left',
        'axes.titlepad': 4.0,
        'axes.linewidth': 0.6,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4,
        'ytick.minor.width': 0.4,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'axes.grid': False,
        'lines.linewidth': 1.2,
        'lines.markersize': 4.5,
        'lines.solid_capstyle': 'butt',
        'legend.frameon': False,
        'legend.handlelength': 2.4,
        'legend.borderaxespad': 0.3,
        # Ten pixels a millimetre, so the canvas holds the printed size
        # exactly and no rounding takes a fraction off the 140 mm.
        'figure.dpi': 254,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        # The size set on the figure is the printed size, so nothing may
        # crop it on the way out.
        'savefig.bbox': None,
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': 2 * MM,
        'figure.constrained_layout.w_pad': 2 * MM,
    })


def _figure(height_mm, ncols=1, nrows=1, **kwargs):
    return plt.subplots(nrows, ncols, figsize=(WIDTH, height_mm * MM), **kwargs)


def _panel(ax, letter, title=None) -> None:
    """A letter for the caption to point at, and a short name beside it."""
    ax.set_title(f'({letter})' + (f' {title}' if title else ''))


def _number(value, pattern='{:,.0f}') -> str:
    """A tick label with a separator for thousands and a true minus sign."""
    return pattern.format(value).replace('-', '\u2212')


def _thousands(ax, axis='y') -> None:
    target = ax.yaxis if axis == 'y' else ax.xaxis
    target.set_major_formatter(FuncFormatter(lambda v, _: _number(v)))


def _load(name):
    with open(os.path.join(ROOT, name), encoding='utf-8') as handle:
        return json.load(handle)


def _save(fig, filename):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, filename)
    # No creation date and no producer string, so a figure drawn twice from
    # the same artifact is the same file and a change in one is a change in
    # what it shows.
    fig.savefig(path, metadata={'CreationDate': None, 'Producer': None,
                                'Creator': None})
    plt.close(fig)
    return path


def _dots(ax, rows, colours=None, markers=None, labels=True):
    """An estimate and its interval on each row, against a zero line.

    A bar drawn from zero puts the weight of the figure on an area, and what
    each row reports is a point and the width of the interval around it.
    """
    n = len(rows)
    colours = colours or [INK] * n
    markers = markers or ['o'] * n
    ax.axvline(0.0, color=RULE, linewidth=0.6, zorder=1)
    for y, ((_, mean, low, high), colour, marker) in enumerate(
            zip(rows, colours, markers)):
        ax.plot([low, high], [y, y], color=colour, linewidth=1.4, zorder=2)
        ax.plot([mean], [y], marker=marker, markersize=5.5, color=colour,
                markeredgecolor='white', markeredgewidth=0.7, linestyle='none',
                zorder=3)
    ax.set_yticks(range(n))
    if labels:
        ax.set_yticklabels([name for name, _, _, _ in rows])
    else:
        # Hidden and not emptied. The panels share one y axis, so emptying
        # the labels of one empties them on every panel beside it.
        ax.tick_params(axis='y', labelleft=False)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)


# ── 1. the decomposition ─────────────────────────────────────────────────
def fig_decomposition(data='output/facility_arms.json') -> str:
    payload = _load(data)
    contrasts = payload['contrasts']
    order = ['committed_quoting', 'pricing_schedule', 'capital_flight']
    fig, axes = _figure(42, ncols=2, sharey=True)
    for ax, letter, key, title in (
            (axes[0], 'a', 'delta_peak', 'Peak executable cost'),
            (axes[1], 'b', 'delta_cost', 'Realised cost')):
        rows = []
        for name in order:
            block = contrasts.get(name, {}).get(key)
            if not block:
                continue
            rows.append((CHANNEL_LABEL[name], block['mean'],
                         block['ci'][0], block['ci'][1]))
        _dots(ax, rows, labels=ax is axes[0])
        ax.set_xlabel('Change, basis points')
        _panel(ax, letter, title)
    return _save(fig, 'decomposition.pdf')


# ── 2. the path of the dislocation ───────────────────────────────────────
def fig_dislocation_path(data='output/figure_data.json') -> str:
    payload = _load(data)
    offsets = payload['path_offsets']
    fig, ax = _figure(58)
    for arm in ARM_LABEL:
        series = payload['path'].get(arm)
        if series is None:
            continue
        line, = ax.plot(offsets, series, label=ARM_LABEL[arm],
                        color=ARM_COLOUR[arm],
                        linewidth=1.5 if arm == 'none' else 1.2)
        if ARM_DASH[arm]:
            line.set_dashes(ARM_DASH[arm])
    ax.set_xlim(0, max(offsets))
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Periods after the shock')
    ax.set_ylabel('Round trip cost, basis points')
    ax.legend(loc='upper right', ncol=1)
    return _save(fig, 'dislocation_path.pdf')


# ── 3. resilience in its three parts ─────────────────────────────────────
def fig_resilience(data='output/facility_arms.json') -> str:
    """Amplitude, decay and persistence, which is what resilience decomposes into.

    A market is resilient when a shock displaces it little, when the
    displacement decays quickly and when it does not linger. An arrangement can
    do well on one and badly on another, so the three are drawn beside each
    other and not summarised into one number. Each is drawn with the sign the
    text reports. The earlier figure turned the sign of the decay so that left
    meant better in every panel, and the number a reader took off it then had
    the opposite sign to the one printed in the paragraph beside it.
    """
    payload = _load(data)
    arms = [a for a in ARM_LABEL if a in payload['arms'] and a != 'none']
    fig, axes = _figure(48, ncols=3, sharey=True)
    panels = ((axes[0], 'a', 'delta_peak', 'Amplitude', 'Peak, basis points'),
              (axes[1], 'b', 'delta_decay_rate', 'Decay', 'Rate per period'),
              (axes[2], 'c', 'delta_excess', 'Persistence',
               'Cumulative excess'))
    for ax, letter, key, title, xlabel in panels:
        rows, colours, markers = [], [], []
        for arm in arms:
            block = payload['arms'].get(arm, {}).get(key)
            if not isinstance(block, dict) or block['mean'] != block['mean']:
                continue
            rows.append((ARM_LABEL[arm], block['mean'],
                         block['ci'][0], block['ci'][1]))
            colours.append(ARM_COLOUR[arm])
            markers.append(ARM_MARKER[arm])
        if not rows:
            continue
        _dots(ax, rows, colours, markers, labels=ax is axes[0])
        ax.xaxis.set_major_locator(MaxNLocator(3))
        if key == 'delta_excess':
            _thousands(ax, 'x')
        ax.set_xlabel(xlabel)
        _panel(ax, letter, title)
    return _save(fig, 'resilience.pdf')


# ── 4. the two cost measures ─────────────────────────────────────────────
def fig_cost_measures(data='output/facility_arms.json') -> str:
    # A panel each, and not two series on one axis. The quoted measure reaches
    # thirty eight basis points where the realised one lives between two and
    # four, so a shared scale sized by the first compressed the second into
    # marks a reader cannot order. The reversal this section reports is an
    # ordering inside the realised measure, so the figure that carried both
    # on one axis hid the very thing it was drawn to show. The intervals
    # come with them, since the reversal is small and its width matters.
    payload = _load(data)
    arms = [a for a in ARM_LABEL if a in payload['arms'] and a != 'none']
    fig, axes = _figure(46, ncols=2, sharey=True)
    for ax, letter, key, title in (
            (axes[0], 'a', 'delta_cost', 'Realised cost'),
            (axes[1], 'b', 'delta_quoted_cost', 'Quoted cost')):
        rows = [(ARM_LABEL[a], payload['arms'][a][key]['mean'],
                 payload['arms'][a][key]['ci'][0],
                 payload['arms'][a][key]['ci'][1]) for a in arms]
        _dots(ax, rows, [ARM_COLOUR[a] for a in arms],
              [ARM_MARKER[a] for a in arms], labels=ax is axes[0])
        ax.set_xlabel('Change, basis points')
        _panel(ax, letter, title)
    return _save(fig, 'cost_measures.pdf')


# ── 5. executability by size ─────────────────────────────────────────────
def fig_availability(data='output/figure_data.json') -> str:
    """The share of crisis periods each arm can fill, as a shaded table.

    Twenty five shares, most of them at one hundred or at zero, are a table
    and not a chart. Grouped bars made the reader count columns to find the
    two arms still quoting at three hundred units, while a cell per arm and
    size states each share and lets the shading carry the pattern.
    """
    payload = _load(data)
    served = payload['availability']
    sizes = sorted({float(k) for arm in served.values() for k in arm})
    arms = [a for a in ARM_LABEL if a in served]
    share = np.array([[served[a][str(s)] * 100.0 for s in sizes] for a in arms])
    fig, ax = _figure(46)
    # One hue, light to a middle blue, cut short of white so an empty cell
    # still reads as a cell and short of dark so every figure can stay in
    # the text colour and no cell becomes a solid block.
    ramp = mpl.colors.LinearSegmentedColormap.from_list(
        'served', ['#F2F6FC', '#BFD5F0', '#7FACE0'])
    ax.pcolormesh(np.arange(len(sizes) + 1), np.arange(len(arms) + 1), share,
                  cmap=ramp, vmin=0.0, vmax=100.0, edgecolors='white',
                  linewidth=1.5)
    for i in range(len(arms)):
        for j in range(len(sizes)):
            value = share[i, j]
            ax.text(j + 0.5, i + 0.5, f'{value:.0f}', ha='center',
                    va='center', color=INK)
    ax.set_xticks(np.arange(len(sizes)) + 0.5)
    ax.set_xticklabels([f'{s:,.0f}' for s in sizes])
    ax.set_yticks(np.arange(len(arms)) + 0.5)
    ax.set_yticklabels([ARM_LABEL[a] for a in arms])
    ax.set_ylim(len(arms), 0)
    ax.tick_params(length=0)
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('Trade size, base units')
    return _save(fig, 'availability_by_size.pdf')


# ── 6. cost by size, and where the book stops ────────────────────────────
def fig_size_curve(data='output/figure_data.json') -> str:
    # Both axes logarithmic. On a linear scale the pool's cost at eight hundred
    # units set the frame and the book, which charges between one and five
    # basis points, ran along the axis where nobody could read it.
    payload = _load(data)
    grid = payload['size_grid']
    curve = payload['size_curve']
    book = [curve[str(s)]['book'] for s in grid]
    pool = [curve[str(s)]['pool'] for s in grid]
    finite = [s for s, b in zip(grid, book) if np.isfinite(b)]
    fig, ax = _figure(58)
    ax.plot(finite, [b for b in book if np.isfinite(b)], color=CONTROL,
            marker=ARM_MARKER['none'], markersize=4, label='Order book')
    ax.plot(grid, pool, color=POOL, marker=ARM_MARKER['reserve'],
            markersize=4, label='Reserve priced pool')
    ax.set_xscale('log')
    ax.set_yscale('log')
    if finite and len(finite) < len(grid):
        edge = max(finite)
        ax.axvline(edge, color=RULE, linewidth=0.6, zorder=1)
        ax.annotate('Largest size the book fills', xy=(edge, 1.0),
                    xycoords=('data', 'axes fraction'), xytext=(-4, -2),
                    textcoords='offset points', ha='right', va='top',
                    fontsize=SMALL_PT)
    plain = FuncFormatter(lambda v, _: _number(v) if v >= 1 else f'{v:g}')
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.set_xlabel('Trade size, base units')
    ax.set_ylabel('Round trip cost, basis points')
    ax.legend(loc='center left')
    return _save(fig, 'size_curve.pdf')


# ── 7. the fee frontier ──────────────────────────────────────────────────
def fig_fee_frontier(data='output/figure_data.json') -> str:
    # Three panels where there were two. The calm earnings are more than three
    # orders of magnitude below the crisis loss, so on the axis they shared they were
    # drawn as a line along zero, and a reader could not see that they exist
    # at one and two basis points and vanish from five. The calm panel keeps
    # the unit of the crisis panel and writes its ticks out in full. A power
    # of ten in the label would set its exponent below the 6 pt the publisher
    # allows for a superscript.
    payload = _load(data)
    frontier = payload['frontier']
    fees = sorted(float(k) for k in frontier)
    calm = [frontier[str(f)]['calm'] for f in fees]
    crisis = [frontier[str(f)]['crisis'] for f in fees]
    breakeven = [(c / (c - k) * 100.0) if (c > 0 and k < 0) else 0.0
                 for c, k in zip(calm, crisis)]
    fig, axes = _figure(50, ncols=3)
    for ax, letter, title, values, ylabel in (
            (axes[0], 'a', 'Crisis window', crisis,
             'Result, per cent of capital'),
            (axes[1], 'b', 'Calm window', calm,
             'Result, per cent of capital'),
            (axes[2], 'c', 'Crisis share covered', breakeven,
             'Per cent of windows')):
        ax.axhline(0.0, color=RULE, linewidth=0.6, zorder=1)
        ax.plot(fees, values, color=POOL, marker=ARM_MARKER['reserve'],
                markersize=4, zorder=2)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlim(0, 21)
        ax.set_xlabel('Fee, basis points')
        ax.set_ylabel(ylabel)
        _panel(ax, letter, title)
    axes[1].set_yticks([0.0, 1e-5, 2e-5])
    axes[1].yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: _number(v, '{:.5f}') if v else '0'))
    return _save(fig, 'fee_frontier.pdf')


# ── 8. what happens to the providers ─────────────────────────────────────
def fig_providers(data='output/figure_data.json') -> str:
    # The count of committed providers is the mean over seeds and the other
    # three panels are medians. On the median seed no provider leaves inside
    # the window, so the median count was a flat line at five on a scale of
    # tenths, while the departures the text reports happen on a minority of
    # seeds and only the mean carries them.
    payload = _load(data)
    offsets = payload['path_offsets']
    block = payload['providers']
    fig, axes = _figure(88, ncols=2, nrows=2)
    for ax, letter, title, series, ylabel in (
            (axes[0][0], 'a', 'Reserves in the pool',
             [v * 100 for v in block['reserves']], 'Per cent of opening'),
            (axes[0][1], 'b', 'Capital in provider wallets',
             [v / 1e3 for v in block['wallets']], 'Thousand quote units'),
            (axes[1][0], 'c', 'Providers still committed',
             payload['provider_exits']['open_mean'], 'Mean count'),
            (axes[1][1], 'd', "The pool's own price", block['cost'],
             'Round trip, basis points')):
        ax.plot(offsets, series, color=POOL)
        ax.set_xlim(0, max(offsets))
        ax.set_xlabel('Periods after the shock')
        ax.set_ylabel(ylabel)
        _panel(ax, letter, title)
    axes[1][0].set_ylim(0, 5.5)
    return _save(fig, 'provider_fate.pdf')


# ── 9. what each arm returns for what it consumes ────────────────────────
def fig_efficiency(pattern='output/resilience/welfare_{}.json') -> str:
    """Customer benefit against provider loss, one point per arm.

    The question H5 asks is not whether an arrangement is worth having but
    which of them returns most for what it consumes, and a table of two
    columns hides the ratio the question is about.
    """
    arms = ('reserve', 'reserve_frozen', 'dealer_of_last_resort', 'passive_book')
    fig, ax = _figure(68)
    points = []
    for arm in arms:
        try:
            summary = _load(pattern.format(arm))['summary']
        except (OSError, KeyError):
            continue
        block = summary['medians']
        bounds = summary.get('bootstrap_95_intervals_on_median', {})
        points.append((arm, block['matched_notional_user_benefit_bps'],
                       -block['lp_operating_result'],
                       bounds.get('matched_notional_user_benefit_bps'),
                       bounds.get('lp_operating_result')))
    # The limits are fixed before anything is drawn into the plane. The rays
    # run far past the markers, so autoscaling on them would move the frame
    # out from under any label already placed against it.
    xmax = max(b for _, b, _, _, _ in points) * 1.30
    ymax = max(l for _, _, l, _, _ in points) * 1.45
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, ymax)

    # Iso cost rays: every point on one of them buys a basis point at the
    # same price, so the reader can order the arms without arithmetic. Each
    # is labelled where it leaves the frame, clear of the markers.
    for ratio in (100, 200, 300):
        if ratio * xmax <= ymax:
            edge, offset, ha, va = (xmax, ratio * xmax), (-3, 3), 'right', 'bottom'
        else:
            edge, offset, ha, va = (ymax / ratio, ymax), (3, -3), 'left', 'top'
        ax.plot([0.0, edge[0]], [0.0, edge[1]], color=RULE, linewidth=0.5,
                zorder=1)
        ax.annotate(f'{ratio} per bp', edge, xytext=offset,
                    textcoords='offset points', fontsize=SMALL_PT,
                    color=INK, ha=ha, va=va)

    # The arms fall into close pairs. Within a pair the upper label is thrown
    # up and the lower one down, so the two never meet in the middle.
    def _offset(n):
        _, bx, ly, _, _ = points[n]
        rest = [(abs(bx - b) / xmax + abs(ly - l) / ymax, l)
                for m, (_, b, l, _, _) in enumerate(points) if m != n]
        return (7, 4) if ly >= min(rest)[1] else (7, -10)

    for n, (arm, benefit, loss, b_ci, l_ci) in enumerate(points):
        colour = ARM_COLOUR[arm]
        if b_ci:
            ax.plot(b_ci, [loss, loss], color=colour, linewidth=1.0, zorder=2)
        if l_ci:
            ax.plot([benefit, benefit], [-l_ci[1], -l_ci[0]], color=colour,
                    linewidth=1.0, zorder=2)
        ax.plot([benefit], [loss], marker=ARM_MARKER[arm], markersize=6.5,
                color=colour, markeredgecolor='white', markeredgewidth=0.8,
                linestyle='none', zorder=3, label=ARM_LABEL[arm])
        ax.annotate(f'{loss / benefit:,.0f} per bp', (benefit, loss),
                    xytext=_offset(n), textcoords='offset points',
                    fontsize=SMALL_PT, color=INK, zorder=4)
    ax.set_xlabel('Customer benefit, basis points')
    ax.set_ylabel('Provider loss, quote units')
    ax.legend(loc='upper left')
    return _save(fig, 'efficiency.pdf')


# ── 10. the capacity threshold ───────────────────────────────────────────
def fig_cascade(data='output/figure_data.json') -> str:
    # The effect on paired seeds and its interval, and not two medians. The
    # gap between the median peak with the channel on and the median with it
    # off is not the effect the paired design measures, and the prose quotes
    # the effect, so the figure that drew the two medians disagreed with the
    # numbers printed beside it at every severity.
    payload = _load(data)
    grid = payload['severity_grid']
    effect = payload['cascade_effect']
    mean = [effect[str(v)]['mean'] for v in grid]
    low = [effect[str(v)]['ci'][0] for v in grid]
    high = [effect[str(v)]['ci'][1] for v in grid]
    fig, ax = _figure(55)
    ax.axhline(0.0, color=RULE, linewidth=0.6, zorder=1)
    ax.axvline(1.0, color=RULE, linewidth=0.6, zorder=1)
    ax.annotate('Calibrated severity', xy=(1.0, 1.0),
                xycoords=('data', 'axes fraction'), xytext=(-4, -2),
                textcoords='offset points', ha='right', va='top',
                fontsize=SMALL_PT)
    ax.plot(grid, mean, color=INK, linewidth=0.8, zorder=2)
    for v, m, lo, hi in zip(grid, mean, low, high):
        ax.plot([v, v], [lo, hi], color=INK, linewidth=1.4, zorder=2)
        ax.plot([v], [m], marker='o', markersize=5.5, color=INK,
                markeredgecolor='white', markeredgewidth=0.7, zorder=3)
    ax.set_xticks(grid)
    ax.set_xlim(min(grid) - 0.08, max(grid) + 0.08)
    ax.set_xlabel('Severity of the shock, multiple of the calibrated one')
    ax.set_ylabel('Added peak round trip, basis points')
    return _save(fig, 'capacity_threshold.pdf')


# ── 11. the second pair ──────────────────────────────────────────────────
def fig_pair_comparison(main='output/resilience/welfare_{}.json',
                        branch='output/eurchf/welfare_{}.json') -> str:
    """What the arms return and what they consume, on two pairs.

    The ordering the main pair reports is not a property of the designs. It
    turns on the size of the dislocation, and the second pair carries one an
    order of magnitude larger, so the panel puts the two beside each other
    and asserts neither as the result.
    """
    arms = ('reserve', 'dealer_of_last_resort', 'passive_book')
    labels = ['Reserve\npriced pool', 'Obliged\nquoter', 'Passive\nladder']
    series = []
    for pattern in (main, branch):
        benefit, bounds, ratio = [], [], []
        for arm in arms:
            summary = _load(pattern.format(arm))['summary']
            block = summary['medians']
            b = float(block['matched_notional_user_benefit_bps'])
            loss = -float(block['lp_operating_result'])
            benefit.append(b)
            bounds.append(summary.get('bootstrap_95_intervals_on_median', {})
                          .get('matched_notional_user_benefit_bps'))
            ratio.append(loss / b if b else float('nan'))
        series.append((benefit, bounds, ratio))

    fig, axes = _figure(55, ncols=2)
    x = np.arange(len(arms))
    # The pair is told by the fill of the marker and the arm by its colour
    # and shape, which every other figure gives it as well.
    pairs = (('EUR/USD, March 2020', -0.12, True),
             ('EUR/CHF, January 2015', 0.12, False))
    for ax, letter, index, title, ylabel in (
            (axes[0], 'a', 0, 'Customer benefit', 'Basis points'),
            (axes[1], 'b', 2, 'Cost per basis point of benefit',
             'Provider loss per basis point')):
        for (benefit, bounds, ratio), (name, shift, filled) in zip(series, pairs):
            values = (benefit, bounds, ratio)[index]
            for i, arm in enumerate(arms):
                colour = ARM_COLOUR[arm]
                if index == 0 and bounds[i]:
                    ax.plot([x[i] + shift] * 2, bounds[i], color=colour,
                            linewidth=1.2, zorder=2)
                ax.plot([x[i] + shift], [values[i]],
                        marker=ARM_MARKER[arm], markersize=6, color=colour,
                        markerfacecolor=colour if filled else 'white',
                        markeredgewidth=1.0, linestyle='none', zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(arms) - 0.5)
        ax.tick_params(axis='x', length=0)
        ax.set_ylabel(ylabel)
        _panel(ax, letter, title)
    axes[0].set_ylim(bottom=0)
    # The right panel spans thirty to one, which no linear axis shows.
    axes[1].set_yscale('log')
    # Labels at one, two and five of each decade, since two labelled ticks
    # leave the reader to interpolate on a scale that does not interpolate.
    axes[1].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: _number(v)))
    handles = [mpl.lines.Line2D([], [], marker='o', linestyle='none',
                                markersize=6, color=INK,
                                markerfacecolor=INK if filled else 'white',
                                label=name)
               for name, _, filled in pairs]
    axes[0].legend(handles=handles, loc='upper right')
    return _save(fig, 'pair_comparison.pdf')


def draw_all() -> list:
    """Draw every figure, reporting the ones whose data is not there yet."""
    use_journal_style()
    drawn = []
    for maker in ALL:
        try:
            drawn.append(maker())
        except Exception as exc:
            print(f'  {maker.__name__}: {exc}')
    return drawn


# Every figure the manuscript prints, in the order it prints them. The list
# sits below the last function in this file so that it can name all of them.
# A list placed above them would leave the figures it cannot reach outside the
# figure command, where they go stale without saying so.
ALL = (fig_decomposition, fig_dislocation_path, fig_resilience,
       fig_cost_measures, fig_availability, fig_size_curve, fig_fee_frontier,
       fig_providers, fig_efficiency, fig_cascade, fig_pair_comparison)


if __name__ == '__main__':
    for path in draw_all():
        print(os.path.relpath(path, ROOT))
