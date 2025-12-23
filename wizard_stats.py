"""
Wizard Card Game Statistics Analysis

This script analyzes Wizard card game scorecards that were transcribed from
pencil-and-paper records. It handles data cleaning, calculates per-round
performance, and generates player and game statistics.

Scoring Rules:
- Make exact bid: +20 points + 10 points per trick bid
- Miss bid: -10 points per trick over/under

Variant played: Bids cannot sum to total tricks available (someone must fail)
"""

import pandas as pd
import numpy as np
import os
import re
from dataclasses import dataclass
from typing import Optional


# Player name aliases - normalize different names for the same person
PLAYER_ALIASES = {
    'Manfred': 'Dad',
    'Dagmar': 'Mom',
    'Dagmard': 'Mom',  # typo
    'Raph': 'Ralph',   # typo
}


@dataclass
class RoundResult:
    """Results for a single player in a single round."""
    game_id: str
    player: str
    round_num: int
    bid: Optional[int]
    cumulative_score: Optional[int]
    round_score: Optional[int]
    tricks_taken: Optional[int] = None
    made_bid: Optional[bool] = None
    tricks_certain: bool = False  # True if tricks_taken is unambiguous


def normalize_player_name(name: str) -> str:
    """Normalize player names using aliases."""
    return PLAYER_ALIASES.get(name, name)


def load_games(raw_dir: str = "data/raw") -> dict[str, pd.DataFrame]:
    """Load all game xlsx files from the raw data directory."""
    games = {}
    for fname in sorted(os.listdir(raw_dir)):
        if fname.endswith('.xlsx'):
            path = os.path.join(raw_dir, fname)
            xlsx = pd.ExcelFile(path)
            # Use first sheet
            df = pd.read_excel(xlsx, sheet_name=0)
            game_id = fname.replace('.xlsx', '')
            games[game_id] = df
    return games


def extract_players(df: pd.DataFrame) -> list[str]:
    """Extract player names from column headers."""
    players = []
    for col in df.columns:
        if '(Score)' in col:
            player = col.replace('(Score)', '').strip()
            players.append(player)
    return players


def clean_value(val) -> Optional[int]:
    """Convert a value to int, handling missing/invalid values."""
    if pd.isna(val):
        return None
    if isinstance(val, str):
        val = val.strip()
        if val in ['—', '-', '', 'nan']:
            return None
        try:
            return int(val)
        except ValueError:
            return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def calculate_round_score(prev_cumulative: Optional[int],
                          curr_cumulative: Optional[int]) -> Optional[int]:
    """Calculate the score earned in a single round."""
    if prev_cumulative is None or curr_cumulative is None:
        return None
    return curr_cumulative - prev_cumulative


def determine_tricks_and_success(round_score: Optional[int],
                                  bid: Optional[int]) -> tuple[Optional[int], Optional[bool]]:
    """
    Determine tricks taken and whether bid was made based on round score.

    Scoring:
    - Made bid: score = 20 + 10 * bid (so tricks = bid)
    - Missed bid: score = -10 * |tricks - bid|

    Returns: (tricks_taken, made_bid)
    """
    if round_score is None or bid is None:
        return None, None

    # Check if bid was made (score = 20 + 10*bid)
    expected_made_score = 20 + 10 * bid
    if round_score == expected_made_score:
        return bid, True

    # Bid was missed - calculate tricks from penalty
    # score = -10 * |tricks - bid|
    # |tricks - bid| = -score / 10
    if round_score > 0:
        # Positive score but not the expected "made bid" score is unusual
        # This might indicate data issues
        return None, None

    diff = -round_score // 10
    # Could be over or under - we need to figure out which
    # If tricks > bid: tricks = bid + diff
    # If tricks < bid: tricks = bid - diff
    # Without additional info, we'll record the absolute difference
    # For now, assume over-bid is less common in practice
    tricks_under = bid - diff
    tricks_over = bid + diff

    # Both are possible - we'll need context to determine
    # For simplicity, we'll store the diff and mark as not made
    # We can infer more accurately by looking at total tricks per round
    return None, False  # Will refine this later


def parse_game(game_id: str, df: pd.DataFrame) -> list[RoundResult]:
    """Parse a single game into RoundResult objects."""
    results = []
    players = extract_players(df)

    for player in players:
        score_col = f"{player}(Score)"
        bid_col = f"{player}(Bid)"
        normalized_player = normalize_player_name(player)

        prev_cumulative = 0  # Starting score is 0

        for idx, row in df.iterrows():
            round_num = clean_value(row['Round'])
            if round_num is None:
                continue

            cumulative_score = clean_value(row.get(score_col))
            bid = clean_value(row.get(bid_col))

            round_score = calculate_round_score(prev_cumulative, cumulative_score)
            tricks_taken, made_bid = determine_tricks_and_success(round_score, bid)

            results.append(RoundResult(
                game_id=game_id,
                player=normalized_player,
                round_num=round_num,
                bid=bid,
                cumulative_score=cumulative_score,
                round_score=round_score,
                tricks_taken=tricks_taken,
                made_bid=made_bid
            ))

            if cumulative_score is not None:
                prev_cumulative = cumulative_score

    return results


def refine_tricks_taken(results: list[RoundResult]) -> tuple[list[RoundResult], dict]:
    """
    Refine tricks_taken calculation using constraint satisfaction.

    Total tricks in a round = round number
    Sum of all players' tricks = round number

    Returns: (results, solution_stats) where solution_stats tracks certainty
    """
    from itertools import product
    from collections import defaultdict

    rounds = defaultdict(list)
    for r in results:
        rounds[(r.game_id, r.round_num)].append(r)

    solution_stats = {
        'certain': 0,      # Unique solution found
        'ambiguous': 0,    # Multiple valid solutions
        'no_solution': 0,  # No valid solution (data error?)
        'made_bid': 0,     # Known from made bid
    }

    for (game_id, round_num), round_results in rounds.items():
        total_tricks = round_num

        # First pass: identify known tricks (from made bids)
        known_tricks = 0
        unknown_players = []
        for r in round_results:
            if r.made_bid and r.bid is not None:
                r.tricks_taken = r.bid
                r.tricks_certain = True
                known_tricks += r.bid
                solution_stats['made_bid'] += 1
            elif r.made_bid is False and r.round_score is not None and r.bid is not None:
                unknown_players.append(r)

        remaining_tricks = total_tricks - known_tricks

        if len(unknown_players) == 0:
            continue
        elif len(unknown_players) == 1:
            # Only one unknown - must have taken all remaining
            unknown_players[0].tricks_taken = remaining_tricks
            unknown_players[0].tricks_certain = True
            solution_stats['certain'] += 1
        else:
            # Multiple unknowns - solve system of equations
            # For each player: tricks ∈ {bid - diff, bid + diff}
            # Constraint: sum(tricks) = remaining_tricks

            # Build possible values for each unknown player
            possibilities = []
            for r in unknown_players:
                diff = -r.round_score // 10
                options = set()
                opt1 = r.bid + diff  # took more than bid
                opt2 = r.bid - diff  # took fewer than bid

                # Filter by basic constraints
                if 0 <= opt1 <= total_tricks:
                    options.add(opt1)
                if 0 <= opt2 <= total_tricks:
                    options.add(opt2)

                possibilities.append((r, list(options)))

            # Find all valid combinations
            valid_solutions = []
            option_lists = [opts for _, opts in possibilities]

            if all(len(opts) > 0 for opts in option_lists):
                for combo in product(*option_lists):
                    if sum(combo) == remaining_tricks:
                        valid_solutions.append(combo)

            if len(valid_solutions) == 1:
                # Unique solution!
                for i, (r, _) in enumerate(possibilities):
                    r.tricks_taken = valid_solutions[0][i]
                    r.tricks_certain = True
                solution_stats['certain'] += len(unknown_players)
            elif len(valid_solutions) > 1:
                # Multiple solutions - mark as ambiguous
                # Still assign a value (first solution) but mark uncertain
                for i, (r, _) in enumerate(possibilities):
                    r.tricks_taken = valid_solutions[0][i]
                    r.tricks_certain = False
                solution_stats['ambiguous'] += len(unknown_players)
            else:
                # No valid solution - data inconsistency
                for r, opts in possibilities:
                    if len(opts) == 1:
                        r.tricks_taken = opts[0]
                    elif len(opts) > 1:
                        r.tricks_taken = opts[0]  # arbitrary
                    r.tricks_certain = False
                solution_stats['no_solution'] += len(unknown_players)

    return results, solution_stats


def build_dataframe(results: list[RoundResult]) -> pd.DataFrame:
    """Convert results to a pandas DataFrame."""
    data = []
    for r in results:
        data.append({
            'game_id': r.game_id,
            'player': r.player,
            'round': r.round_num,
            'bid': r.bid,
            'cumulative_score': r.cumulative_score,
            'round_score': r.round_score,
            'tricks_taken': r.tricks_taken,
            'made_bid': r.made_bid,
            'tricks_certain': r.tricks_certain
        })
    return pd.DataFrame(data)


def player_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-player statistics across all games."""
    stats = []

    for player in df['player'].unique():
        player_df = df[df['player'] == player]

        games_played = player_df['game_id'].nunique()
        rounds_played = len(player_df[player_df['bid'].notna()])

        # Bid success rate
        valid_bids = player_df[player_df['made_bid'].notna()]
        bids_made = valid_bids['made_bid'].sum()
        bid_success_rate = bids_made / len(valid_bids) if len(valid_bids) > 0 else None

        # Average bid
        avg_bid = player_df['bid'].mean()

        # Zero bids
        zero_bids = (player_df['bid'] == 0).sum()
        zero_bid_pct = zero_bids / rounds_played if rounds_played > 0 else None

        # Zero bid success rate
        zero_bid_rounds = player_df[player_df['bid'] == 0]
        zero_bid_success = zero_bid_rounds[zero_bid_rounds['made_bid'] == True]
        zero_bid_success_rate = len(zero_bid_success) / len(zero_bid_rounds) if len(zero_bid_rounds) > 0 else None

        # Average round score
        avg_round_score = player_df['round_score'].mean()

        # Final scores per game
        final_scores = []
        for game_id in player_df['game_id'].unique():
            game_df = player_df[player_df['game_id'] == game_id]
            final_score = game_df['cumulative_score'].iloc[-1]
            if pd.notna(final_score):
                final_scores.append(final_score)

        avg_final_score = np.mean(final_scores) if final_scores else None

        # Wins (highest final score in game)
        wins = 0
        for game_id in player_df['game_id'].unique():
            game_final = df[df['game_id'] == game_id].groupby('player')['cumulative_score'].last()
            if player in game_final.index and game_final[player] == game_final.max():
                wins += 1

        stats.append({
            'player': player,
            'games_played': games_played,
            'rounds_played': rounds_played,
            'bids_made': bids_made,
            'bid_success_rate': bid_success_rate,
            'avg_bid': avg_bid,
            'zero_bid_pct': zero_bid_pct,
            'zero_bid_success_rate': zero_bid_success_rate,
            'avg_round_score': avg_round_score,
            'avg_final_score': avg_final_score,
            'wins': wins
        })

    return pd.DataFrame(stats).sort_values('avg_final_score', ascending=False)


def game_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-game statistics."""
    stats = []

    for game_id in df['game_id'].unique():
        game_df = df[df['game_id'] == game_id]

        players = game_df['player'].unique().tolist()
        num_players = len(players)
        num_rounds = game_df['round'].max()

        # Final standings
        final_scores = game_df.groupby('player')['cumulative_score'].last().sort_values(ascending=False)
        winner = final_scores.index[0]
        winning_score = final_scores.iloc[0]

        # Bid statistics
        total_bids = game_df['bid'].sum()
        total_tricks = sum(range(1, num_rounds + 1))

        # Overall bid success rate
        valid_bids = game_df[game_df['made_bid'].notna()]
        game_bid_success = valid_bids['made_bid'].mean() if len(valid_bids) > 0 else None

        stats.append({
            'game_id': game_id,
            'players': ', '.join(players),
            'num_players': num_players,
            'num_rounds': num_rounds,
            'winner': winner,
            'winning_score': winning_score,
            'total_tricks_available': total_tricks,
            'bid_success_rate': game_bid_success
        })

    return pd.DataFrame(stats)


def round_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze performance by round number across all games."""
    round_stats = []

    for round_num in sorted(df['round'].unique()):
        round_df = df[df['round'] == round_num]

        avg_bid = round_df['bid'].mean()

        valid_bids = round_df[round_df['made_bid'].notna()]
        bid_success_rate = valid_bids['made_bid'].mean() if len(valid_bids) > 0 else None

        avg_round_score = round_df['round_score'].mean()

        # Zero bid frequency
        zero_bid_pct = (round_df['bid'] == 0).mean()

        round_stats.append({
            'round': round_num,
            'tricks_available': round_num,
            'avg_bid': avg_bid,
            'bid_success_rate': bid_success_rate,
            'zero_bid_pct': zero_bid_pct,
            'avg_round_score': avg_round_score,
            'num_observations': len(round_df)
        })

    return pd.DataFrame(round_stats)


def calibration_statistics(df: pd.DataFrame, certain_only: bool = True) -> pd.DataFrame:
    """
    Calculate calibration metrics for each player.

    Calibration measures how well a player's bids predict their actual tricks taken.

    Metrics:
    - accuracy_mae: Mean Absolute Error - average distance between bid and tricks
    - bias: Mean Signed Error - positive means overbidding, negative means underbidding
    - consistency_std: Standard deviation of errors - lower means more predictable

    Args:
        df: DataFrame with round data
        certain_only: If True, only use rounds where tricks_taken is unambiguous
    """
    # Filter to rows where we have both bid and tricks_taken
    cal_df = df[df['tricks_taken'].notna() & df['bid'].notna()].copy()

    # Filter to certain data only if requested
    if certain_only and 'tricks_certain' in cal_df.columns:
        cal_df = cal_df[cal_df['tricks_certain'] == True]

    if len(cal_df) == 0:
        return pd.DataFrame()

    # Calculate bid error (positive = overbid, negative = underbid)
    cal_df['bid_error'] = cal_df['bid'] - cal_df['tricks_taken']
    cal_df['abs_error'] = cal_df['bid_error'].abs()

    stats = []
    for player in sorted(cal_df['player'].unique()):
        pdata = cal_df[cal_df['player'] == player]
        n = len(pdata)

        if n == 0:
            continue

        mae = pdata['abs_error'].mean()
        bias = pdata['bid_error'].mean()
        std = pdata['bid_error'].std() if n > 1 else 0.0
        success_rate = pdata['made_bid'].mean() if pdata['made_bid'].notna().any() else None

        # Determine bias direction for display
        if bias < -0.1:
            bias_direction = 'underbids'
        elif bias > 0.1:
            bias_direction = 'overbids'
        else:
            bias_direction = 'balanced'

        stats.append({
            'player': player,
            'calibration_rounds': n,
            'accuracy_mae': mae,
            'bias': bias,
            'bias_direction': bias_direction,
            'consistency_std': std,
            'bid_success_rate': success_rate
        })

    return pd.DataFrame(stats).sort_values('accuracy_mae')


def strategy_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate strategy metrics for each player.

    Analyzes the relationship between bidding aggression and success.
    """
    # Filter to valid data
    strat_df = df[df['bid'].notna() & df['round_score'].notna()].copy()

    if len(strat_df) == 0:
        return pd.DataFrame()

    # Calculate fair share and aggression
    game_players = strat_df.groupby('game_id')['player'].nunique()
    strat_df['num_players'] = strat_df['game_id'].map(game_players)
    strat_df['fair_share'] = strat_df['round'] / strat_df['num_players']
    strat_df['aggression'] = strat_df['bid'] / strat_df['fair_share']

    stats = []
    for player in sorted(strat_df['player'].unique()):
        pdata = strat_df[strat_df['player'] == player]
        n = len(pdata)

        if n == 0:
            continue

        aggression = pdata['aggression'].mean()
        avg_bid = pdata['bid'].mean()
        avg_score = pdata['round_score'].mean()

        # Calculate tricks if available
        tricks_data = pdata[pdata['tricks_taken'].notna()]
        avg_tricks = tricks_data['tricks_taken'].mean() if len(tricks_data) > 0 else None

        stats.append({
            'player': player,
            'strategy_rounds': n,
            'aggression': aggression,
            'avg_bid': avg_bid,
            'avg_tricks': avg_tricks,
            'avg_round_score': avg_score
        })

    return pd.DataFrame(stats).sort_values('avg_round_score', ascending=False)


def bid_expected_value(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate expected value statistics by bid level."""
    ev_df = df[df['bid'].notna() & df['round_score'].notna()].copy()

    stats = []
    for bid in range(0, 8):
        bdata = ev_df[ev_df['bid'] == bid]
        if len(bdata) >= 5:
            success_val = 20 + 10 * bid
            success_rate = bdata['made_bid'].mean() if bdata['made_bid'].notna().any() else 0
            avg_score = bdata['round_score'].mean()

            fail_data = bdata[bdata['made_bid'] == False]
            avg_fail_cost = -fail_data['round_score'].mean() if len(fail_data) > 0 else 10

            # Break-even calculation
            breakeven = avg_fail_cost / (success_val + avg_fail_cost)
            profitable = success_rate > breakeven

            stats.append({
                'bid': bid,
                'count': len(bdata),
                'success_rate': success_rate,
                'avg_score': avg_score,
                'success_value': success_val,
                'avg_fail_cost': avg_fail_cost,
                'breakeven_rate': breakeven,
                'profitable': profitable
            })

    return pd.DataFrame(stats)


def head_to_head_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Calculate head-to-head records between players.

    Returns:
        h2h_matrix: DataFrame with win rates (row player vs column player)
        h2h_games: DataFrame with number of games played together
        h2h_details: DataFrame with detailed matchup records
    """
    from itertools import combinations

    # Get players per game
    game_players = df.groupby('game_id')['player'].apply(set).to_dict()

    # Calculate final rankings per game
    game_results = df.groupby(['game_id', 'player'])['cumulative_score'].last().reset_index()
    game_results['rank'] = game_results.groupby('game_id')['cumulative_score'].rank(ascending=False)

    # Get all players with more than 1 game
    player_games = df.groupby('player')['game_id'].nunique()
    regulars = player_games[player_games > 1].index.tolist()

    # Build head-to-head matrices
    h2h_matrix = pd.DataFrame(index=regulars, columns=regulars, dtype=float)
    h2h_games = pd.DataFrame(0, index=regulars, columns=regulars, dtype=int)
    h2h_details = []

    for p1 in regulars:
        for p2 in regulars:
            if p1 == p2:
                h2h_matrix.loc[p1, p2] = np.nan
                h2h_games.loc[p1, p2] = 0
                continue

            # Find games where both played
            common_games = [g for g, ps in game_players.items() if p1 in ps and p2 in ps]
            h2h_games.loc[p1, p2] = len(common_games)

            if len(common_games) == 0:
                h2h_matrix.loc[p1, p2] = np.nan
                continue

            p1_wins = 0
            p1_round_wins = 0
            p2_round_wins = 0

            for game in common_games:
                g_ranks = game_results[game_results['game_id'] == game].set_index('player')['rank']
                if p1 in g_ranks.index and p2 in g_ranks.index:
                    if g_ranks[p1] < g_ranks[p2]:  # lower rank = better
                        p1_wins += 1

                # Round-by-round comparison
                g_rounds = df[df['game_id'] == game]
                for r in g_rounds['round'].unique():
                    r_data = g_rounds[g_rounds['round'] == r].set_index('player')
                    if p1 in r_data.index and p2 in r_data.index:
                        if pd.notna(r_data.loc[p1, 'round_score']) and pd.notna(r_data.loc[p2, 'round_score']):
                            if r_data.loc[p1, 'round_score'] > r_data.loc[p2, 'round_score']:
                                p1_round_wins += 1
                            elif r_data.loc[p1, 'round_score'] < r_data.loc[p2, 'round_score']:
                                p2_round_wins += 1

            win_rate = p1_wins / len(common_games)
            h2h_matrix.loc[p1, p2] = win_rate

            # Only store one direction to avoid duplicates
            if p1 < p2:
                h2h_details.append({
                    'player1': p1,
                    'player2': p2,
                    'games_together': len(common_games),
                    'p1_game_wins': p1_wins,
                    'p2_game_wins': len(common_games) - p1_wins,
                    'p1_round_wins': p1_round_wins,
                    'p2_round_wins': p2_round_wins,
                    'p1_win_rate': win_rate,
                    'p2_win_rate': 1 - win_rate
                })

    return h2h_matrix, h2h_games, pd.DataFrame(h2h_details)


def nemesis_analysis(h2h_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Find each player's nemesis (opponent they struggle most against)
    and favorite opponent (opponent they dominate).
    """
    results = []

    for player in h2h_matrix.index:
        row = h2h_matrix.loc[player].dropna()
        if len(row) == 0:
            continue

        nemesis = row.idxmin()
        nemesis_rate = row.min()

        favorite = row.idxmax()
        favorite_rate = row.max()

        results.append({
            'player': player,
            'nemesis': nemesis,
            'nemesis_win_rate': nemesis_rate,
            'favorite_opponent': favorite,
            'favorite_win_rate': favorite_rate,
            'avg_win_rate': row.mean()
        })

    return pd.DataFrame(results).sort_values('avg_win_rate', ascending=False)


def print_column_definitions():
    """Print definitions of key columns used in the analysis."""
    print("=" * 70)
    print("COLUMN DEFINITIONS")
    print("=" * 70)

    definitions = """
PLAYER STATISTICS TABLE:
  Player      - Player name (aliases normalized: Manfred→Dad, Dagmar→Mom)
  Games       - Number of games played
  Wins        - Games won (highest final score)
  Bid%        - Bid success rate: % of rounds where exact bid was made
  AvgBid      - Average bid per round
  Zero%       - % of rounds where player bid zero
  AvgRound    - Average points scored per round
  AvgFinal    - Average final score across all games played

CALIBRATION TABLE:
  Calibration measures how well a player's bids predict actual tricks taken.

  Rounds      - Number of rounds with complete bid/tricks data
  MAE         - Mean Absolute Error: avg|bid - tricks_taken|
                Lower is better. Measures prediction accuracy.
                MAE of 0.5 means bids are off by half a trick on average.
  Bias        - Mean Signed Error: avg(bid - tricks_taken)
                Negative = underbids (takes MORE than bid)
                Positive = overbids (takes LESS than bid)
                Zero = unbiased predictor
  StdDev      - Standard deviation of bid errors
                Lower = more consistent/predictable errors
                High StdDev = unpredictable, varies by situation
  Bid%        - Success rate (for reference)

ROUND ANALYSIS TABLE:
  Round       - Round number (also equals cards dealt per player)
  Tricks      - Total tricks available in the round (= round number)
  AvgBid      - Average bid across all players and games for this round
  Bid%        - Bid success rate for this round
  Zero%       - % of players who bid zero in this round
  AvgScore    - Average points scored per player in this round

STRATEGY TABLE:
  Aggression  - bid / fair_share, where fair_share = round / num_players
                >1.0 = bids more than "fair share" (aggressive)
                <1.0 = bids less than "fair share" (conservative)
  AvgBid      - Average bid per round
  AvgTricks   - Average tricks actually taken per round
  AvgScore    - Average points per round (key performance metric)

EXPECTED VALUE BY BID:
  SuccessVal  - Points earned if bid is made: 20 + 10×bid
  FailCost    - Average penalty when bid is missed
  BreakEven   - Minimum success rate needed for positive expected value
  Profitable  - Whether actual success rate exceeds break-even

HEAD-TO-HEAD TABLE:
  Win rate matrix showing how often row player beats column player
  when they play in the same game. Only includes players with 2+ games.

NEMESIS ANALYSIS:
  Nemesis     - Opponent this player struggles most against (lowest win rate)
  Favorite    - Opponent this player dominates (highest win rate)
  AvgWinRate  - Average win rate across all opponents

SCORING RULES:
  Made bid:   +20 points + (10 × tricks bid)
  Missed bid: -10 points × |tricks taken - tricks bid|

VARIANT: Total bids cannot equal available tricks (someone must fail)
"""
    print(definitions)


def print_summary(df: pd.DataFrame, player_stats: pd.DataFrame,
                  game_stats: pd.DataFrame, round_stats: pd.DataFrame,
                  calibration_stats: pd.DataFrame, strategy_stats: pd.DataFrame,
                  ev_stats: pd.DataFrame, h2h_matrix: pd.DataFrame,
                  nemesis_stats: pd.DataFrame):
    """Print a formatted summary of all statistics."""

    print_column_definitions()

    print("=" * 70)
    print("WIZARD CARD GAME STATISTICS SUMMARY")
    print("=" * 70)

    print(f"\nTotal games analyzed: {df['game_id'].nunique()}")
    print(f"Total rounds played: {len(df)}")
    print(f"Unique players: {df['player'].nunique()}")

    print("\n" + "=" * 70)
    print("PLAYER STATISTICS")
    print("=" * 70)

    # Format player stats nicely
    display_cols = ['player', 'games_played', 'wins', 'bid_success_rate',
                    'avg_bid', 'zero_bid_pct', 'avg_round_score', 'avg_final_score']

    print("\n{:<12} {:>6} {:>5} {:>8} {:>8} {:>8} {:>10} {:>12}".format(
        "Player", "Games", "Wins", "Bid%", "AvgBid", "Zero%", "AvgRound", "AvgFinal"))
    print("-" * 70)

    for _, row in player_stats.iterrows():
        bid_pct = f"{row['bid_success_rate']*100:.1f}%" if pd.notna(row['bid_success_rate']) else "N/A"
        zero_pct = f"{row['zero_bid_pct']*100:.1f}%" if pd.notna(row['zero_bid_pct']) else "N/A"
        avg_round = f"{row['avg_round_score']:.1f}" if pd.notna(row['avg_round_score']) else "N/A"
        avg_final = f"{row['avg_final_score']:.0f}" if pd.notna(row['avg_final_score']) else "N/A"
        avg_bid = f"{row['avg_bid']:.2f}" if pd.notna(row['avg_bid']) else "N/A"

        print("{:<12} {:>6} {:>5} {:>8} {:>8} {:>8} {:>10} {:>12}".format(
            row['player'][:12],
            int(row['games_played']),
            int(row['wins']),
            bid_pct,
            avg_bid,
            zero_pct,
            avg_round,
            avg_final
        ))

    # Calibration section
    print("\n" + "=" * 70)
    print("PLAYER CALIBRATION (sorted by accuracy)")
    print("=" * 70)

    print("\n{:<12} {:>6} {:>8} {:>8} {:>12} {:>8} {:>8}".format(
        "Player", "Rounds", "MAE", "Bias", "Direction", "StdDev", "Bid%"))
    print("-" * 70)

    for _, row in calibration_stats.iterrows():
        mae = f"{row['accuracy_mae']:.2f}"
        bias = f"{row['bias']:+.2f}"
        std = f"{row['consistency_std']:.2f}"
        bid_pct = f"{row['bid_success_rate']*100:.0f}%" if pd.notna(row['bid_success_rate']) else "N/A"

        print("{:<12} {:>6} {:>8} {:>8} {:>12} {:>8} {:>8}".format(
            row['player'][:12],
            int(row['calibration_rounds']),
            mae,
            bias,
            row['bias_direction'],
            std,
            bid_pct
        ))

    # Calibration insights
    print("\n" + "-" * 70)
    print("CALIBRATION INSIGHTS:")

    # Best calibrated
    best = calibration_stats.iloc[0]
    print(f"  Best calibrated: {best['player']} (MAE={best['accuracy_mae']:.2f})")

    # Biggest underbidder
    underbidders = calibration_stats[calibration_stats['bias'] < 0]
    if len(underbidders) > 0:
        worst_under = underbidders.loc[underbidders['bias'].idxmin()]
        print(f"  Biggest underbidder: {worst_under['player']} "
              f"(takes {-worst_under['bias']:.1f} more tricks than bid)")

    # Most consistent
    most_consistent = calibration_stats.loc[calibration_stats['consistency_std'].idxmin()]
    print(f"  Most consistent: {most_consistent['player']} "
          f"(StdDev={most_consistent['consistency_std']:.2f})")

    # Overall tendency
    avg_bias = calibration_stats['bias'].mean()
    if avg_bias < -0.1:
        print(f"  Overall tendency: Players underbid by {-avg_bias:.2f} tricks on average")
    elif avg_bias > 0.1:
        print(f"  Overall tendency: Players overbid by {avg_bias:.2f} tricks on average")
    else:
        print(f"  Overall tendency: Players are roughly balanced (avg bias: {avg_bias:.2f})")

    print("\n" + "=" * 70)
    print("GAME SUMMARIES")
    print("=" * 70)

    for _, row in game_stats.iterrows():
        print(f"\n{row['game_id']}:")
        print(f"  Players: {row['players']}")
        print(f"  Rounds: {row['num_rounds']}")
        print(f"  Winner: {row['winner']} ({row['winning_score']:.0f} points)")
        bid_pct = f"{row['bid_success_rate']*100:.1f}%" if pd.notna(row['bid_success_rate']) else "N/A"
        print(f"  Bid Success Rate: {bid_pct}")

    print("\n" + "=" * 70)
    print("ROUND ANALYSIS (aggregated across all games)")
    print("=" * 70)

    print("\n{:>6} {:>8} {:>8} {:>10} {:>10} {:>8}".format(
        "Round", "Tricks", "AvgBid", "Bid%", "Zero%", "AvgScore"))
    print("-" * 55)

    for _, row in round_stats.iterrows():
        bid_pct = f"{row['bid_success_rate']*100:.1f}%" if pd.notna(row['bid_success_rate']) else "N/A"
        zero_pct = f"{row['zero_bid_pct']*100:.1f}%" if pd.notna(row['zero_bid_pct']) else "N/A"
        avg_score = f"{row['avg_round_score']:.1f}" if pd.notna(row['avg_round_score']) else "N/A"
        avg_bid = f"{row['avg_bid']:.2f}" if pd.notna(row['avg_bid']) else "N/A"

        print("{:>6} {:>8} {:>8} {:>10} {:>10} {:>8}".format(
            int(row['round']),
            int(row['tricks_available']),
            avg_bid,
            bid_pct,
            zero_pct,
            avg_score
        ))

    # Strategy section
    print("\n" + "=" * 70)
    print("STRATEGY ANALYSIS (sorted by avg score)")
    print("=" * 70)

    print("\n{:<12} {:>10} {:>8} {:>10} {:>10}".format(
        "Player", "Aggression", "AvgBid", "AvgTricks", "AvgScore"))
    print("-" * 55)

    for _, row in strategy_stats.iterrows():
        agg = f"{row['aggression']:.2f}"
        avg_tricks = f"{row['avg_tricks']:.2f}" if pd.notna(row['avg_tricks']) else "N/A"
        print("{:<12} {:>10} {:>8.2f} {:>10} {:>10.1f}".format(
            row['player'][:12],
            agg,
            row['avg_bid'],
            avg_tricks,
            row['avg_round_score']
        ))

    # Expected value by bid
    print("\n" + "=" * 70)
    print("EXPECTED VALUE BY BID LEVEL")
    print("=" * 70)

    print("\n{:>5} {:>8} {:>10} {:>10} {:>10} {:>12}".format(
        "Bid", "Count", "AvgScore", "Success%", "BreakEven%", "Status"))
    print("-" * 60)

    for _, row in ev_stats.iterrows():
        status = "PROFITABLE" if row['profitable'] else "unprofitable"
        print("{:>5} {:>8} {:>10.1f} {:>10.0%} {:>10.0%} {:>12}".format(
            int(row['bid']),
            int(row['count']),
            row['avg_score'],
            row['success_rate'],
            row['breakeven_rate'],
            status
        ))

    # Strategy insights
    print("\n" + "-" * 70)
    print("STRATEGY INSIGHTS:")

    # Best avg score
    best_scorer = strategy_stats.iloc[0]
    print(f"  Highest avg score: {best_scorer['player']} "
          f"({best_scorer['avg_round_score']:.1f} pts/round, "
          f"aggression={best_scorer['aggression']:.2f})")

    # Correlation insight
    if len(strategy_stats) > 3:
        corr = strategy_stats['aggression'].corr(strategy_stats['avg_round_score'])
        if corr > 0.3:
            print(f"  Aggression correlates with scoring (r={corr:.2f})")
        elif corr < -0.3:
            print(f"  Conservative play correlates with scoring (r={corr:.2f})")

    # Best bid level
    best_bid = ev_stats.loc[ev_stats['avg_score'].idxmax()]
    print(f"  Highest EV bid level: Bid {int(best_bid['bid'])} "
          f"(avg {best_bid['avg_score']:.1f} pts, {best_bid['success_rate']:.0%} success)")

    # Key strategic insight
    print(f"\n  KEY INSIGHT: Higher bids have higher expected value when made.")
    print(f"  Winners tend to bid aggressively AND take more tricks than bid.")

    # Head-to-head section
    if len(h2h_matrix) > 0:
        print("\n" + "=" * 70)
        print("HEAD-TO-HEAD WIN RATES (row player vs column player)")
        print("=" * 70)
        print("\n(Only players with 2+ games shown)")

        # Format matrix for display
        h2h_display = h2h_matrix.copy()
        for col in h2h_display.columns:
            h2h_display[col] = h2h_display[col].apply(
                lambda x: f"{x:.0%}" if pd.notna(x) else "-"
            )
        print("\n" + h2h_display.to_string())

        # Nemesis section
        print("\n" + "=" * 70)
        print("PLAYER RIVALRIES")
        print("=" * 70)

        print("\n{:<12} {:>12} {:>8} {:>12} {:>8} {:>10}".format(
            "Player", "Nemesis", "WinRate", "Favorite", "WinRate", "AvgWin%"))
        print("-" * 70)

        for _, row in nemesis_stats.iterrows():
            print("{:<12} {:>12} {:>8.0%} {:>12} {:>8.0%} {:>10.0%}".format(
                row['player'][:12],
                row['nemesis'][:12],
                row['nemesis_win_rate'],
                row['favorite_opponent'][:12],
                row['favorite_win_rate'],
                row['avg_win_rate']
            ))

        print("\n" + "-" * 70)
        print("RIVALRY INSIGHTS:")

        # Find biggest domination
        if len(nemesis_stats) > 0:
            best_dominator = nemesis_stats.loc[nemesis_stats['favorite_win_rate'].idxmax()]
            print(f"  Biggest domination: {best_dominator['player']} beats "
                  f"{best_dominator['favorite_opponent']} {best_dominator['favorite_win_rate']:.0%}")

            # Find most even rivalry
            most_even_rate = nemesis_stats['nemesis_win_rate'].max()
            most_even = nemesis_stats[nemesis_stats['nemesis_win_rate'] == most_even_rate].iloc[0]
            print(f"  Most competitive: {most_even['player']} vs {most_even['nemesis']} "
                  f"({most_even['nemesis_win_rate']:.0%})")


def main():
    """Main analysis pipeline."""
    print("Loading game data...")
    games = load_games()
    print(f"Loaded {len(games)} games")

    print("\nParsing game results...")
    all_results = []
    for game_id, df in games.items():
        results = parse_game(game_id, df)
        all_results.extend(results)

    print(f"Parsed {len(all_results)} player-round records")

    print("\nRefining tricks calculations...")
    all_results, solution_stats = refine_tricks_taken(all_results)

    print("\nTricks calculation certainty:")
    print(f"  Made bid (certain):     {solution_stats['made_bid']}")
    print(f"  Solved uniquely:        {solution_stats['certain']}")
    print(f"  Ambiguous (multiple):   {solution_stats['ambiguous']}")
    print(f"  No valid solution:      {solution_stats['no_solution']}")
    total_solved = solution_stats['made_bid'] + solution_stats['certain']
    total_uncertain = solution_stats['ambiguous'] + solution_stats['no_solution']
    print(f"  >> Certain: {total_solved} ({100*total_solved/(total_solved+total_uncertain):.1f}%)")
    print(f"  >> Uncertain: {total_uncertain} ({100*total_uncertain/(total_solved+total_uncertain):.1f}%)")

    print("\nBuilding analysis dataframe...")
    df = build_dataframe(all_results)

    print("\nCalculating statistics...")
    player_stats = player_statistics(df)
    game_stats = game_statistics(df)
    round_stats = round_analysis(df)
    cal_stats = calibration_statistics(df)
    strat_stats = strategy_statistics(df)
    ev_stats = bid_expected_value(df)
    h2h_matrix, h2h_games, h2h_details = head_to_head_statistics(df)
    nemesis_stats = nemesis_analysis(h2h_matrix)

    # Print summary
    print_summary(df, player_stats, game_stats, round_stats, cal_stats,
                  strat_stats, ev_stats, h2h_matrix, nemesis_stats)

    # Save cleaned data
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/all_rounds.csv', index=False)
    player_stats.to_csv('data/processed/player_stats.csv', index=False)
    game_stats.to_csv('data/processed/game_stats.csv', index=False)
    round_stats.to_csv('data/processed/round_stats.csv', index=False)
    cal_stats.to_csv('data/processed/calibration_stats.csv', index=False)
    strat_stats.to_csv('data/processed/strategy_stats.csv', index=False)
    ev_stats.to_csv('data/processed/bid_expected_value.csv', index=False)
    h2h_matrix.to_csv('data/processed/head_to_head_matrix.csv')
    h2h_games.to_csv('data/processed/head_to_head_games.csv')
    h2h_details.to_csv('data/processed/head_to_head_details.csv', index=False)
    nemesis_stats.to_csv('data/processed/nemesis_stats.csv', index=False)

    print("\n" + "=" * 70)
    print("Data saved to data/processed/")
    print("  - all_rounds.csv: Full cleaned dataset")
    print("  - player_stats.csv: Player statistics")
    print("  - game_stats.csv: Game summaries")
    print("  - round_stats.csv: Round analysis")
    print("  - calibration_stats.csv: Player calibration metrics")
    print("  - strategy_stats.csv: Player strategy metrics")
    print("  - bid_expected_value.csv: Expected value by bid level")
    print("  - head_to_head_matrix.csv: H2H win rate matrix")
    print("  - head_to_head_details.csv: Detailed matchup records")
    print("  - nemesis_stats.csv: Player rivalries")
    print("=" * 70)

    return df, player_stats, game_stats, round_stats, cal_stats, strat_stats, ev_stats, h2h_matrix, nemesis_stats


if __name__ == "__main__":
    main()
