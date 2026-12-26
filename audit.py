"""
Check every scoresheet against the rules of Wizard, and fix what can be fixed.

A round is consistent when, for the players at the table:
  - each score change is +20 + 10*bid (made) or -10 per trick missed
  - tricks taken add up to the round number
  - bids do NOT add up to the round number (house rule)

A failing round gets a correction only if exactly one single-cell change
explains it. Everything else goes to data/open_questions.csv, to be settled
with the original scoresheet. data/raw is never modified.

Usage: python audit.py            rewrite data/corrections.csv (inferred rows),
                                  data/open_questions.csv and data/clean/
       python audit.py --check    only report, exit 1 if the files are stale
Other rows in corrections.csv are kept as is and applied first, so confirmed
fixes always win: "scoresheet" (misreading settled by the photo) and "scoring
slip" (the paper itself has an adding mistake; later totals are fixed too).
"""

import re
import sys
from itertools import product
from pathlib import Path

import pandas as pd

RAW, CLEAN = Path('data/raw'), Path('data/clean')
CORRECTIONS, QUESTIONS = Path('data/corrections.csv'), Path('data/open_questions.csv')
GAMES = Path('data/games.csv')
ALIASES = {'Manfred': 'Dad', 'Dagmar': 'Mom', 'Dagmard': 'Mom', 'Raph': 'Ralph'}
COLS = ['game_id', 'round', 'player', 'field', 'raw', 'corrected', 'source', 'reason']


def number(v):
    try:
        return int(float(str(v).replace('\u2212', '-').strip()))
    except ValueError:
        return None


def game_number(game_id):
    return int(game_id.split('_')[1])


def read_raw(game_id):
    """Return {player: {'score': [...], 'bid': [...]}} in sheet order."""
    df = pd.read_excel(RAW / f'{game_id}.xlsx', sheet_name=0)
    game = {}
    for col in df.columns:
        m = re.match(r'(.+?)\s*\((Score|Bid)\)$', str(col))
        if m:
            name = ALIASES.get(m[1].strip(), m[1].strip())
            game.setdefault(name, {})[m[2].lower()] = [number(v) for v in df[col]]
    assert [number(v) for v in df['Round']] == list(range(1, len(df) + 1)), game_id
    return game


def apply(game, rows):
    for r in rows:
        i = int(r['round']) - 1
        old = game[r['player']][r['field']][i]
        want = None if pd.isna(r['raw']) else int(r['raw'])
        assert old == want, f"{r['game_id']} R{r['round']} {r['player']}: sheet has {old}, correction expects {want}"
        game[r['player']][r['field']][i] = int(r['corrected'])
    return game


def tricks(change, bid, rnd):
    """Possible tricks taken; [] if impossible, None if data is missing."""
    if change is None or bid is None:
        return None
    if change == 20 + 10 * bid:
        return [bid] if bid <= rnd else []
    if change < 0 and change % 10 == 0:
        miss = -change // 10
        return [t for t in (bid - miss, bid + miss) if 0 <= t <= rnd]
    return []


def problems(game, i):
    """List what is wrong in round index i."""
    n = len(next(iter(game.values()))['score'])
    if not 0 <= i < n:
        return []
    out, options = [], []
    for p, x in game.items():
        prev = 0 if i == 0 else x['score'][i - 1]
        cur = x['score'][i]
        change = None if prev is None or cur is None else cur - prev
        opt = tricks(change, x['bid'][i], i + 1)
        if opt == []:
            out.append(f"{p}: {change:+d} is impossible with a bid of {x['bid'][i]}")
        if opt is None:
            out.append(f'{p}: score or bid missing')
        options.append(opt)
    if not out and not any(sum(c) == i + 1 for c in product(*options)):
        out.append(f'tricks cannot add up to {i + 1}')
    bids = [x['bid'][i] for x in game.values()]
    if None not in bids and sum(bids) == i + 1:
        out.append(f'bids add up to {i + 1}, which the house rule forbids')
    return out


def candidates(game, i):
    """Single-cell changes after which round i and any round they touch are consistent.

    Returns {change: number of failing rounds it repairs}."""
    n = len(next(iter(game.values()))['score'])
    before = {j: bool(problems(game, j)) for j in (i - 1, i, i + 1)}
    found = {}
    for p, x in game.items():
        trials = [('bid', i, v, (i,)) for v in range(i + 2)]
        trials += [('score', j, v, (j, j + 1)) for j in (i - 1, i) if j >= 0 for v in range(-300, 900, 10)]
        for field, j, value, touched in trials:
            old = x[field][j]
            if old is None or value == old:
                continue
            x[field][j] = value
            if not any(problems(game, k) for k in touched):
                found[(p, field, j, old, value)] = sum(before.get(k, False) for k in touched if k < n)
            x[field][j] = old
    return found


def likely_slip(game, i):
    """Explain round i as one adding mistake on the paper, carried through later totals.

    Holds when one player scored points that do not match the bid, and having
    made the bid is what lets the tricks add up."""
    bad, others = [], []
    for p, x in game.items():
        prev, cur = 0 if i == 0 else x['score'][i - 1], x['score'][i]
        if prev is None or cur is None or x['bid'][i] is None:
            return ''
        opt = tricks(cur - prev, x['bid'][i], i + 1)
        if opt:
            others.append(opt)
        else:
            bad.append((p, cur - prev, x['bid'][i]))
    if len(bad) != 1 or bad[0][1] <= 0 or sum(x['bid'][i] for x in game.values()) == i + 1:
        return ''
    p, change, bid = bad[0]
    if not any(sum(c) + bid == i + 1 for c in product(*others)):
        return ''
    off = change - (20 + 10 * bid)
    return f"{p} made {bid} but was given {change:+d} instead of {20 + 10 * bid:+d}; later totals would be {abs(off)} too {'high' if off > 0 else 'low'}"


def infer(game):
    """Apply corrections that are the only (or only one-cell) explanation."""
    done = []
    changed = True
    while changed:
        changed = False
        for i in range(len(next(iter(game.values()))['score'])):
            why = problems(game, i)
            if not why:
                continue
            found = candidates(game, i)
            pick = list(found) if len(found) == 1 else [c for c, k in found.items() if k > 1]
            if len(pick) == 1:
                p, field, j, old, new = pick[0]
                game[p][field][j] = new
                note = 'only single-cell change that fixes the round'
                if found[pick[0]] > 1:
                    note = f'one change that fixes rounds {j + 1} and {j + 2}'
                done.append(dict(round=j + 1, player=p, field=field, raw=old, corrected=new,
                                 source='inferred', reason=f"{note} ({'; '.join(why)})"))
                changed = True
    return done


def main():
    games = pd.read_csv(GAMES).set_index('game_id')
    ids = sorted((f.stem for f in RAW.glob('game_*.xlsx')), key=game_number)
    assert set(ids) == set(games.index), 'data/games.csv and data/raw list different games'
    kept = pd.read_csv(CORRECTIONS) if CORRECTIONS.exists() else pd.DataFrame(columns=COLS)
    kept = kept[kept['source'] != 'inferred']
    fixes, questions, clean = [], [], {}
    for g in ids:
        confirmed = kept[kept['game_id'] == g].to_dict('records')
        game = apply(read_raw(g), confirmed)
        fixes += confirmed
        if games.loc[g, 'rounds_reliable'] == 'yes':
            fixes += [dict(game_id=g, **d) for d in infer(game)]
            for i in range(len(next(iter(game.values()))['score'])):
                why = problems(game, i)
                if why:
                    opts = [f"{p} {f} round {j + 1}: {a} -> {b}" for (p, f, j, a, b) in candidates(game, i)]
                    few = '; '.join(opts) if 0 < len(opts) <= 6 else (f'{len(opts)} possible' if opts else 'none')
                    checked = pd.notna(games.loc[g, 'photo'])
                    questions.append(dict(game_id=g, round=i + 1, photo_checked='yes' if checked else 'no', problem='; '.join(why), single_cell_fixes=few,
                                          likely_scoring_slip='' if opts else likely_slip(game, i)))
        clean[g] = pd.DataFrame({'Round': range(1, len(next(iter(game.values()))['score']) + 1),
                                 **{f'{p}({f.title()})': pd.array(x[f], dtype='Int64')
                                    for p, x in game.items() for f in ('score', 'bid')}})
        notes = {}
        for d in fixes:
            if d['game_id'] == g:
                was = 'blank' if pd.isna(d['raw']) else int(d['raw'])
                notes.setdefault(int(d['round']), []).append(
                    f"{d['player']} {d['field']} was {was} ({d['source']}): {d['reason']}")
        clean[g]['Notes'] = ['; '.join(notes.get(n, [])) for n in clean[g]['Round']]
    out = {CORRECTIONS: pd.DataFrame(fixes, columns=COLS),
           QUESTIONS: pd.DataFrame(questions, columns=['game_id', 'round', 'photo_checked', 'problem', 'single_cell_fixes', 'likely_scoring_slip']),
           **{CLEAN / f'{g}.csv': d for g, d in clean.items()}}
    stale = []
    for path, d in out.items():
        text = d.to_csv(index=False, lineterminator='\n')
        if '--check' in sys.argv:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path))
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
    print(f'{len(ids)} games, {len(fixes)} corrections applied, {len(questions)} rounds still open')
    if stale:
        sys.exit('Stale, rerun python audit.py: ' + ', '.join(stale))


if __name__ == '__main__':
    main()
