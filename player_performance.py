"""
Wizard Card Game - Player Performance Visualizations

Run after wizard_stats.py. Usage: python player_performance.py [game_id]
game_id is the game to highlight (default: the latest one with a known date).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

INK, MUTED, GRID, GRAY = '#191919', '#666666', '#e6e6e6', '#c4c4c4'
BLUE, ORANGE = '#257de0', '#f47230'
BLUES = LinearSegmentedColormap.from_list(
    'blues', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
MIN_GAMES = 3
OUT = Path('plots')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Inter', 'Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'font.size': 13, 'text.color': INK, 'axes.labelcolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': GRID,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'xtick.major.size': 0, 'ytick.major.size': 0,
})


def load():
    rounds = pd.read_csv('data/processed/all_rounds.csv').query('reliable')
    g = rounds[rounds['finished']].groupby(['game_id', 'player'])
    res = g['cumulative_score'].last().rename('final').reset_index()
    by_game = res.groupby('game_id')
    res['n'] = by_game['player'].transform('count')
    res['rounds'] = res['game_id'].map(rounds.groupby('game_id')['round'].max())
    # Points per round relative to the average of the other players at the table
    others = (by_game['final'].transform('sum') - res['final']) / (res['n'] - 1)
    res['margin'] = (res['final'] - others) / res['rounds']
    top = res['final'] == by_game['final'].transform('max')
    res['win'] = top / top.groupby(res['game_id']).transform('sum')  # ties split
    games = res['player'].value_counts()
    return rounds, res, games[games >= MIN_GAMES].index.tolist()


def finish(fig, title, subtitle, note, name):
    h = fig.get_figheight()
    fig.text(0.04, 1 - 0.25 / h, title, fontsize=19, fontweight='bold', va='top')
    fig.text(0.04, 1 - 0.68 / h, subtitle, fontsize=13, color=MUTED, va='top', linespacing=1.4)
    fig.text(0.04, 0.2 / h, note, fontsize=10.5, color=MUTED, va='bottom', linespacing=1.4)
    fig.savefig(OUT / name, dpi=160, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT / name}')


def label(game_id):
    return game_id.replace('_', ' ')


def plot_margin(res, regulars, latest):
    d = res[res['player'].isin(regulars)]
    order = d.groupby('player')['margin'].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 7.2))
    fig.subplots_adjust(left=0.2, right=0.96, top=0.74, bottom=0.17)
    rng = np.random.default_rng(1)
    for i, p in enumerate(order):
        x = d[d['player'] == p]
        old, new = x[x['game_id'] != latest], x[x['game_id'] == latest]
        ax.scatter(old['margin'], i + rng.uniform(-.17, .17, len(old)), s=75,
                   color=BLUE, alpha=.45, edgecolor='white', lw=1, zorder=3)
        ax.scatter(new['margin'], [i] * len(new), s=110, color=ORANGE,
                   edgecolor='white', lw=1.5, zorder=5)
        m = x['margin'].mean()
        ax.plot([m, m], [i - .3, i + .3], color=INK, lw=3, zorder=4)
        ax.text(m, i + .34, f'{m:+.1f}', ha='center', va='bottom', fontweight='bold', zorder=6,
                bbox=dict(facecolor='white', edgecolor='none', pad=1))
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(order)), [f'{p}\n{(d.player == p).sum()} games' for p in order], color=INK)
    ax.set_ylim(-.55, len(order) - .3)
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xlabel('Points per round vs. average opponent')
    hs = [plt.Line2D([], [], marker='o', ls='', ms=9, color=BLUE, alpha=.5, label='One game'),
          plt.Line2D([], [], marker='o', ls='', ms=10, color=ORANGE, label=label(latest).capitalize()),
          plt.Line2D([], [], marker='|', ls='', ms=16, mew=3, color=INK, label='Average')]
    ax.legend(handles=hs, ncol=3, loc='lower left', bbox_to_anchor=(-.02, 1.0), frameon=False)
    finish(fig, 'Who beats the table?',
           "Each game's score per round, minus the average of the other players in\nthat game. Dividing by rounds makes short and long games comparable.",
           f'Finished games, players with {MIN_GAMES}+. Vertical scatter within a row is only for legibility.',
           'performance_vs_table.png')


def plot_wins(res, regulars):
    d = res[res['player'].isin(regulars)].assign(exp=lambda x: 1 / x['n'])
    t = d.groupby('player').agg(win=('win', 'sum'), exp=('exp', 'sum'), n=('win', 'size'))
    t = t.assign(diff=t.win - t.exp).sort_values('diff')
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.69, bottom=0.2)
    for i, (p, r) in enumerate(t.iterrows()):
        ax.plot([r.exp, r.win], [i, i], color=GRAY, lw=3, zorder=1, solid_capstyle='round')
        ax.scatter(r.exp, i, s=120, color='white', edgecolor=MUTED, lw=2, zorder=3)
        ax.scatter(r.win, i, s=150, color=BLUE, edgecolor='white', lw=1.5, zorder=4)
        right = r.win >= r.exp
        ax.annotate(f'{r.win:g}', (r.win, i), xytext=(11 if right else -11, 0),
                    textcoords='offset points', va='center', ha='left' if right else 'right',
                    fontweight='bold')
    ax.set_yticks(range(len(t)), [f'{p}\n{int(n)} games' for p, n in t.n.items()], color=INK)
    ax.set_ylim(-.5, len(t) - .5); ax.set_xlim(0, t[['win', 'exp']].max().max() + 1)
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xlabel('Games won')
    hs = [plt.Line2D([], [], marker='o', ls='', ms=11, color=BLUE, label='Actual wins'),
          plt.Line2D([], [], marker='o', ls='', ms=10, mfc='white', mec=MUTED, mew=2, label='Expected by chance')]
    ax.legend(handles=hs, ncol=2, loc='lower left', bbox_to_anchor=(-.02, 1.0), frameon=False)
    finish(fig, 'Wins compared with chance',
           'Expected wins assume every player at the table is equally likely to win,\nso a 3-player game counts for 1/3 and a 6-player game for 1/6.',
           f'Finished games, players with {MIN_GAMES}+. A two-way tie counts as half a win each.',
           'wins_vs_expected.png')
    return t


def plot_bids(rounds, regulars):
    d = rounds[rounds['player'].isin(regulars) & rounds['bid'].notna() & rounds['made_bid'].notna()].copy()
    d['made'] = d['made_bid'].astype(str).eq('True')
    d['b'] = d['bid'].clip(upper=5).astype(int)
    rate = d.pivot_table(index='player', columns='b', values='made', aggfunc='mean')
    cnt = d.pivot_table(index='player', columns='b', values='made', aggfunc='size').fillna(0)
    total = d.groupby('player')['made'].mean().sort_values(ascending=False)
    rate, cnt = rate.loc[total.index], cnt.loc[total.index]
    fig, ax = plt.subplots(figsize=(8, 7.2))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.73, bottom=0.13)
    ax.pcolormesh(np.arange(7) - .5, np.arange(len(rate) + 1) - .5, rate, cmap=BLUES,
                  vmin=.2, vmax=1, edgecolor='white', lw=3)
    for i in range(len(rate)):
        for j in range(6):
            v = rate.iloc[i, j]
            if pd.isna(v):
                continue
            c = 'white' if v > .55 else INK
            ax.text(j, i - .08, f'{v:.0%}', ha='center', va='center', color=c, fontsize=15, fontweight='bold')
            ax.text(j, i + .24, f'{int(cnt.iloc[i, j])} bids', ha='center', va='center', color=c, fontsize=10)
    ax.set_yticks(range(len(rate)), [f'{p}\n{total[p]:.0%} overall' for p in rate.index], color=INK)
    ax.set_xticks(range(6), ['0', '1', '2', '3', '4', '5+'], color=INK)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')
    ax.set_xlabel('Tricks bid', labelpad=8); ax.invert_yaxis()
    for s in ax.spines.values(): s.set_visible(False)
    finish(fig, 'How often each player makes the bid',
           'Share of rounds where the player took exactly the number of tricks bid.\nDarker is better.',
           f'Players with {MIN_GAMES}+ finished games. Leaves out rounds where the recorded score does not\nmatch any possible result for the bid.',
           'bid_success_by_size.png')
    return rate, cnt, total


def plot_race(rounds, latest):
    d = rounds[rounds['game_id'] == latest]
    w = d.pivot(index='round', columns='player', values='cumulative_score')
    w.loc[0] = 0
    w = w.sort_index()
    made = d.assign(m=d['made_bid'].astype(str).eq('True')).groupby('player')['m'].sum()
    order = w.iloc[-1].sort_values(ascending=False).index
    rows = int(np.ceil(len(order) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(8, 1.9 + 2.5 * rows), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.93, top=1 - 1.75 / fig.get_figheight(), bottom=.1, hspace=.38, wspace=.18)
    for ax in axes.flat[len(order):]:
        ax.axis('off')
    for ax, p in zip(axes.flat, order):
        for q in order:
            ax.plot(w.index, w[q], color=GRAY, lw=1.3, zorder=1)
        ax.plot(w.index, w[p], color=BLUE, lw=3, zorder=3, solid_joinstyle='round')
        ax.scatter(w.index[-1], w[p].iloc[-1], s=70, color=BLUE, edgecolor='white', lw=1.5, zorder=4)
        ax.annotate(f'{w[p].iloc[-1]:.0f}', (w.index[-1], w[p].iloc[-1]), xytext=(8, 0),
                    textcoords='offset points', va='center', fontweight='bold')
        ax.set_title(p, loc='left', fontsize=14, fontweight='bold', pad=8)
        ax.set_title(f'{made[p]} of {len(w) - 1} bids made', loc='right', fontsize=11, color=MUTED, pad=8)
        ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
        ax.set_xlim(0, w.index[-1] + .3)
        ax.set_xticks(range(0, int(w.index[-1]) + 1, 2 if w.index[-1] <= 12 else 5))
    for ax in axes[-1]:
        ax.set_xlabel('Round')
    best = w.iloc[-1].max(); winners = [p for p in order if w[p].iloc[-1] == best]
    title = (f'{" and ".join(winners)} tied at {best:.0f}' if len(winners) > 1
             else f'{winners[0]} won with {best:.0f}')
    finish(fig, f'{label(latest).capitalize()}: {title}',
           'Total score after each round. Blue is the named player,\ngray is everyone else.',
           '', f'{latest}_race.png')


def main():
    OUT.mkdir(exist_ok=True)
    rounds, res, regulars = load()
    latest = sys.argv[1] if len(sys.argv) > 1 else (
        pd.read_csv('data/games.csv').dropna(subset='played').sort_values('played')['game_id'].iloc[-1])
    plot_margin(res, regulars, latest)
    print(plot_wins(res, regulars).round(2).to_string())
    print(res[res.player.isin(regulars)].groupby('player')['margin'].agg(['mean', 'std', 'min', 'max']).round(2))
    rate, cnt, total = plot_bids(rounds, regulars)
    print(rate.round(2).to_string()); print(total.round(3).to_string())
    plot_race(rounds, latest)


if __name__ == '__main__':
    main()
