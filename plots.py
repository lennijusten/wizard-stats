"""
Wizard Card Game - Player Dynamics Visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def load_data():
    """Load all processed data."""
    base = Path('data/processed')
    data = {
        'rounds': pd.read_csv(base / 'all_rounds.csv').query('reliable'),
        'players': pd.read_csv(base / 'player_stats.csv'),
        'calibration': pd.read_csv(base / 'calibration_stats.csv'),
        'strategy': pd.read_csv(base / 'strategy_stats.csv'),
        'ev': pd.read_csv(base / 'bid_expected_value.csv'),
        'games': pd.read_csv(base / 'game_stats.csv'),
    }
    # Load head-to-head data if available
    h2h_path = base / 'head_to_head_matrix.csv'
    if h2h_path.exists():
        data['h2h_matrix'] = pd.read_csv(h2h_path, index_col=0)
        data['h2h_games'] = pd.read_csv(base / 'head_to_head_games.csv', index_col=0)
        data['nemesis'] = pd.read_csv(base / 'nemesis_stats.csv')
    return data


def plot_aggression_vs_score(data, ax):
    """Scatter plot of aggression index vs average score."""
    strat = data['strategy']
    players = data['players']

    # Merge to get wins
    merged = strat.merge(players[['player', 'wins', 'games_played']], on='player')
    merged['win_rate'] = merged['wins'] / merged['games_played']

    # Plot all players
    scatter = ax.scatter(merged['aggression'], merged['avg_round_score'],
                         s=merged['games_played'] * 30,
                         c=merged['win_rate'], cmap='RdYlGn',
                         edgecolors='black', linewidth=1,
                         vmin=0, vmax=1)

    # Label players
    for _, row in merged.iterrows():
        ax.annotate(row['player'], (row['aggression'], row['avg_round_score']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='Fair share')
    ax.set_xlabel('Aggression Index (bid / fair share)')
    ax.set_ylabel('Average Score per Round')
    ax.set_title('Bidding Aggression vs Performance\n(size=games played, color=win rate)')

    plt.colorbar(scatter, ax=ax, label='Win Rate')


def plot_calibration_vs_winning(data, ax):
    """Show relationship between calibration and winning."""
    cal = data['calibration']
    players = data['players']

    merged = cal.merge(players[['player', 'wins', 'games_played', 'avg_final_score']], on='player')
    merged['win_rate'] = merged['wins'] / merged['games_played']
    merged = merged.dropna(subset=['avg_final_score'])

    # Filter to players with >2 games
    merged = merged[merged['games_played'] > 2]

    # Color by win rate
    colors = merged['win_rate'].apply(lambda x: 'green' if x > 0.3 else ('gold' if x > 0 else 'red'))

    ax.scatter(merged['accuracy_mae'], merged['avg_final_score'],
               s=merged['games_played'] * 30, c=colors,
               edgecolors='black', linewidth=1)

    for _, row in merged.iterrows():
        ax.annotate(row['player'], (row['accuracy_mae'], row['avg_final_score']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax.set_xlabel('Calibration Error (MAE) - lower is better')
    ax.set_ylabel('Average Final Score')
    ax.set_title('Calibration vs Final Score\n(green=winners, gold=some wins, red=no wins)')

    # Add trend line
    z = np.polyfit(merged['accuracy_mae'], merged['avg_final_score'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(merged['accuracy_mae'].min(), merged['accuracy_mae'].max(), 100)
    ax.plot(x_line, p(x_line), 'k--', alpha=0.3)


def plot_bid_expected_value(data, ax):
    """Bar chart of expected value by bid level."""
    ev = data['ev']

    colors = ['green' if p else 'red' for p in ev['profitable']]
    bars = ax.bar(ev['bid'], ev['avg_score'], color=colors, edgecolor='black', alpha=0.7)

    # Add success rate and count labels
    for i, (_, row) in enumerate(ev.iterrows()):
        ax.annotate(f"{row['success_rate']:.0%}\nn={int(row['count'])}",
                    (row['bid'], row['avg_score'] + 2),
                    ha='center', fontsize=8)

    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Bid')
    ax.set_ylabel('Average Score')
    ax.set_title('Expected Value by Bid Level\n(labels show success rate)')
    ax.set_xticks(ev['bid'])


def plot_player_comparison(data, ax):
    """Grouped bar chart comparing key metrics across regular players."""
    players = data['players']
    cal = data['calibration']
    strat = data['strategy']

    # Merge all data
    merged = players.merge(cal[['player', 'accuracy_mae', 'bias']], on='player')
    merged = merged.merge(strat[['player', 'aggression']], on='player')

    # Filter to regular players (>2 games)
    merged = merged[merged['games_played'] > 2].sort_values('avg_final_score', ascending=True)

    # Normalize metrics for comparison (0-1 scale)
    metrics = {
        'Win Rate': merged['wins'] / merged['games_played'],
        'Bid Success': merged['bid_success_rate'],
        'Aggression': (merged['aggression'] - 0.5) / 1.5,  # normalize ~0.5-2.0 to 0-1
        'Accuracy': 1 - (merged['accuracy_mae'] / merged['accuracy_mae'].max()),  # invert MAE
    }

    x = np.arange(len(merged))
    width = 0.2

    for i, (label, values) in enumerate(metrics.items()):
        ax.barh(x + i*width, values, width, label=label, alpha=0.8)

    ax.set_yticks(x + width * 1.5)
    ax.set_yticklabels(merged['player'])
    ax.set_xlabel('Normalized Score (higher is better)')
    ax.set_title('Player Comparison (Regular Players)')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(0, 1.1)


def plot_bid_vs_tricks(data, ax):
    """Scatter plot of bid vs actual tricks taken."""
    rounds = data['rounds']
    df = rounds[rounds['tricks_taken'].notna() & rounds['bid'].notna()].copy()

    # Add jitter for visibility
    jitter = 0.1
    df['bid_j'] = df['bid'] + np.random.uniform(-jitter, jitter, len(df))
    df['tricks_j'] = df['tricks_taken'] + np.random.uniform(-jitter, jitter, len(df))

    # Color by whether bid was made
    colors = df['made_bid'].map({True: 'green', False: 'red'})

    ax.scatter(df['bid_j'], df['tricks_j'], c=colors, alpha=0.4, s=20)

    # Perfect calibration line
    max_val = max(df['bid'].max(), df['tricks_taken'].max())
    ax.plot([0, max_val], [0, max_val], 'k--', label='Perfect calibration')

    ax.set_xlabel('Bid')
    ax.set_ylabel('Tricks Taken')
    ax.set_title('Bid vs Actual Tricks\n(green=made bid, red=missed)')
    ax.legend()
    ax.set_aspect('equal')


def plot_player_trajectories(data, ax):
    """Line plot showing score progression through a game for each player."""
    rounds = data['rounds']

    # Pick a game with good data (game with most rounds and players)
    games = data['games']
    # Choose game_8 which has 20 rounds
    game_id = 'game_8'

    game_data = rounds[rounds['game_id'] == game_id]

    for player in game_data['player'].unique():
        player_data = game_data[game_data['player'] == player].sort_values('round')
        ax.plot(player_data['round'], player_data['cumulative_score'],
                marker='o', markersize=4, label=player, linewidth=2)

    ax.set_xlabel('Round')
    ax.set_ylabel('Cumulative Score')
    ax.set_title(f'Score Progression - Game 8 (20 rounds)\n{", ".join(game_data["player"].unique())}')
    ax.legend()
    ax.axhline(y=0, color='black', linewidth=0.5)


def plot_underbid_pattern(data, ax):
    """Show the underbidding pattern by player."""
    cal = data['calibration']
    players = data['players']

    merged = cal.merge(players[['player', 'games_played', 'wins']], on='player')

    # Filter to players with >2 games
    merged = merged[merged['games_played'] > 2]
    merged = merged.sort_values('bias')

    colors = ['green' if w > 0 else 'gray' for w in merged['wins']]

    bars = ax.barh(merged['player'], merged['bias'], color=colors, edgecolor='black', alpha=0.7)

    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('Bias (negative = underbids, takes more than bid)')
    ax.set_title('Bidding Bias by Player (>2 games)\n(green = has wins)')

    # Add annotations
    for i, (_, row) in enumerate(merged.iterrows()):
        label = f"{row['bias']:+.2f}"
        left = row['bias'] < 0
        ax.annotate(label, (row['bias'], i), xytext=(-4 if left else 4, 0), textcoords='offset points',
                    ha='right' if left else 'left', va='center', fontsize=8)


def plot_head_to_head_heatmap(data, ax):
    """Heatmap of head-to-head win rates with game counts."""
    if 'h2h_matrix' not in data:
        ax.text(0.5, 0.5, 'No H2H data available', ha='center', va='center')
        return

    h2h = data['h2h_matrix']
    h2h_games = data.get('h2h_games')
    players_df = data['players']

    # Filter to players with >2 games
    regular_players = players_df[players_df['games_played'] > 2]['player'].tolist()
    regular_players = [p for p in regular_players if p in h2h.index]

    h2h = h2h.loc[regular_players, regular_players]
    if h2h_games is not None:
        h2h_games = h2h_games.loc[regular_players, regular_players]

    # Convert to numeric
    h2h_numeric = h2h.apply(pd.to_numeric, errors='coerce')

    # Create annotation labels with win rate and game count
    if h2h_games is not None:
        annot_labels = h2h_numeric.copy().astype(str)
        for i in h2h_numeric.index:
            for j in h2h_numeric.columns:
                if pd.notna(h2h_numeric.loc[i, j]):
                    pct = h2h_numeric.loc[i, j]
                    games = int(h2h_games.loc[i, j])
                    annot_labels.loc[i, j] = f"{pct:.0%}\n({games})"
                else:
                    annot_labels.loc[i, j] = ""
    else:
        annot_labels = True

    mask = h2h_numeric.isna()
    sns.heatmap(h2h_numeric, annot=annot_labels, fmt='', cmap='RdYlGn',
                center=0.5, vmin=0, vmax=1, mask=mask, ax=ax,
                cbar_kws={'label': 'Win Rate'}, annot_kws={'fontsize': 8})
    ax.set_title('Head-to-Head Win Rate (>2 games)\n(row beats column, games in parentheses)')


def plot_h2h_grouped_bars(data, ax):
    """Grouped bar chart showing win rates against each opponent."""
    if 'h2h_matrix' not in data:
        ax.text(0.5, 0.5, 'No H2H data available', ha='center', va='center')
        return

    h2h = data['h2h_matrix']
    players_df = data['players']

    # Filter to players with >2 games
    regular_players = players_df[players_df['games_played'] > 2]['player'].tolist()
    regular_players = [p for p in regular_players if p in h2h.index]

    h2h_filtered = h2h.loc[regular_players, regular_players]
    h2h_numeric = h2h_filtered.apply(pd.to_numeric, errors='coerce')

    # Set up grouped bars
    players = h2h_numeric.index.tolist()
    opponents = h2h_numeric.columns.tolist()
    x = np.arange(len(players))
    width = 0.15
    n_opponents = len(opponents)

    # Get colors from a colormap
    colors = plt.cm.tab10(np.linspace(0, 1, n_opponents))

    for i, opponent in enumerate(opponents):
        win_rates = h2h_numeric[opponent].values
        offset = (i - n_opponents/2 + 0.5) * width
        bars = ax.bar(x + offset, win_rates, width, label=opponent, color=colors[i], alpha=0.8)

    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='50% (even)')
    # Add 50% labels on the line
    for i, player in enumerate(players):
        ax.annotate('50%', (i, 0.52), ha='center', fontsize=8, color='red')

    ax.set_xlabel('Player')
    ax.set_ylabel('Win Rate vs Opponent')
    ax.set_title('Head-to-Head Win Rates by Player\n(each bar = win rate against that opponent)')
    ax.set_xticks(x)
    ax.set_xticklabels(players)
    ax.legend(title='Opponent', loc='upper right', fontsize=8)
    ax.set_ylim(0, 1.1)


def plot_games_by_player_count(data, ax):
    """Grouped bar chart showing how many N-player games each player participated in."""
    rounds = data['rounds']
    players_df = data['players']

    # Calculate number of players per game
    players_per_game = rounds.groupby('game_id')['player'].nunique().reset_index()
    players_per_game.columns = ['game_id', 'num_players']

    # Get unique player-game combinations
    player_games = rounds[['game_id', 'player']].drop_duplicates()

    # Merge to get num_players for each player-game
    player_games = player_games.merge(players_per_game, on='game_id')

    # Filter to players with >2 games
    regular_players = players_df[players_df['games_played'] > 2]['player'].tolist()
    player_games = player_games[player_games['player'].isin(regular_players)]

    # Create crosstab
    crosstab = pd.crosstab(player_games['player'], player_games['num_players'])

    # Sort players by total games
    player_totals = crosstab.sum(axis=1).sort_values(ascending=True)
    crosstab = crosstab.loc[player_totals.index]

    # Plot grouped horizontal bars
    player_counts = sorted(crosstab.columns)
    y = np.arange(len(crosstab))
    width = 0.8 / len(player_counts)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(player_counts)))

    for i, num_players in enumerate(player_counts):
        if num_players in crosstab.columns:
            values = crosstab[num_players].values
            offset = (i - len(player_counts)/2 + 0.5) * width
            bars = ax.barh(y + offset, values, width, label=f'{num_players} players',
                          color=colors[i], alpha=0.8)
            # Add count labels
            for j, v in enumerate(values):
                if v > 0:
                    ax.annotate(str(int(v)), (v + 0.2, y[j] + offset),
                               va='center', fontsize=7)

    ax.set_yticks(y)
    ax.set_yticklabels(crosstab.index)
    ax.set_xlabel('Number of Games')
    ax.set_title('Games Played by Player Count\n(players with >2 games)')
    ax.legend(title='Game Size', loc='lower right', fontsize=8)


def plot_bid_error_distribution(data, ax, certain_only=True):
    """Show distribution of underbids vs overbids vs exact bids per player."""
    rounds = data['rounds']
    players_df = data['players']

    # Filter to rounds with complete data
    df = rounds[rounds['tricks_taken'].notna() & rounds['bid'].notna()].copy()

    # Filter to certain data only if requested
    if certain_only and 'tricks_certain' in df.columns:
        df = df[df['tricks_certain'] == True]

    # Calculate bid error: positive = overbid (took fewer), negative = underbid (took more)
    df['bid_error'] = df['bid'] - df['tricks_taken']

    # Categorize
    df['error_type'] = df['bid_error'].apply(
        lambda x: 'Exact' if x == 0 else ('Overbid\n(took fewer)' if x > 0 else 'Underbid\n(took more)')
    )

    # Filter to players with >2 games
    regular_players = players_df[players_df['games_played'] > 2]['player'].tolist()
    df = df[df['player'].isin(regular_players)]

    # Create crosstab
    crosstab = pd.crosstab(df['player'], df['error_type'])

    # Ensure all columns exist
    for col in ['Underbid\n(took more)', 'Exact', 'Overbid\n(took fewer)']:
        if col not in crosstab.columns:
            crosstab[col] = 0

    # Reorder columns
    crosstab = crosstab[['Underbid\n(took more)', 'Exact', 'Overbid\n(took fewer)']]

    # Sort by underbid ratio
    crosstab['underbid_pct'] = crosstab['Underbid\n(took more)'] / crosstab.sum(axis=1)
    crosstab = crosstab.sort_values('underbid_pct', ascending=True)
    crosstab = crosstab.drop('underbid_pct', axis=1)

    # Plot stacked horizontal bars
    crosstab_pct = crosstab.div(crosstab.sum(axis=1), axis=0) * 100

    colors = ['#d62728', '#2ca02c', '#1f77b4']  # red, green, blue
    crosstab_pct.plot(kind='barh', stacked=True, ax=ax, color=colors, alpha=0.8)

    ax.set_xlabel('Percentage of Rounds')
    ax.set_ylabel('')
    title = 'Bid Accuracy Distribution by Player\n(>2 games, certain data only)' if certain_only else 'Bid Accuracy Distribution by Player\n(>2 games)'
    ax.set_title(title)
    ax.legend(title='Result', loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_xlim(0, 100)

    # Add percentage labels
    for i, player in enumerate(crosstab_pct.index):
        cumsum = 0
        for j, col in enumerate(crosstab_pct.columns):
            val = crosstab_pct.loc[player, col]
            if val > 10:  # Only label if big enough
                ax.annotate(f'{val:.0f}%', (cumsum + val/2, i),
                           ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            cumsum += val


def plot_nemesis_chart(data, ax):
    """Bar chart showing each player's nemesis win rate."""
    if 'nemesis' not in data:
        ax.text(0.5, 0.5, 'No nemesis data available', ha='center', va='center')
        return

    nemesis = data['nemesis']
    players_df = data['players']

    # Filter to players with >2 games
    regular_players = players_df[players_df['games_played'] > 2]['player'].tolist()
    nemesis = nemesis[nemesis['player'].isin(regular_players)]
    nemesis = nemesis.sort_values('avg_win_rate', ascending=True)

    if len(nemesis) == 0:
        ax.text(0.5, 0.5, 'No players with >2 games', ha='center', va='center')
        return

    y_pos = np.arange(len(nemesis))
    width = 0.35

    # Plot nemesis (worst) and favorite (best) win rates
    bars1 = ax.barh(y_pos - width/2, nemesis['nemesis_win_rate'], width,
                    label='vs Nemesis', color='red', alpha=0.7)
    bars2 = ax.barh(y_pos + width/2, nemesis['favorite_win_rate'], width,
                    label='vs Favorite', color='green', alpha=0.7)

    ax.axvline(x=0.5, color='black', linestyle='--', alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(nemesis['player'])
    ax.set_xlabel('Win Rate')
    ax.set_title('Win Rate Range by Player (>2 games)\n(red=worst matchup, green=best matchup)')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 1.1)

    # Add opponent labels
    for i, (_, row) in enumerate(nemesis.iterrows()):
        ax.annotate(row['nemesis'], (row['nemesis_win_rate'] + 0.02, i - width/2),
                    va='center', fontsize=7, color='darkred')
        ax.annotate(row['favorite_opponent'], (row['favorite_win_rate'] + 0.02, i + width/2),
                    va='center', fontsize=7, color='darkgreen')


def main():
    """Generate all plots."""
    print("Loading data...")
    data = load_data()

    print("Creating plots...")

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 20))

    # Plot 1: Aggression vs Score
    ax1 = fig.add_subplot(3, 2, 1)
    plot_aggression_vs_score(data, ax1)

    # Plot 2: Calibration vs Winning
    ax2 = fig.add_subplot(3, 2, 2)
    plot_calibration_vs_winning(data, ax2)

    # Plot 3: Expected Value by Bid
    ax3 = fig.add_subplot(3, 2, 3)
    plot_bid_expected_value(data, ax3)

    # Plot 4: Bid vs Tricks scatter
    ax4 = fig.add_subplot(3, 2, 4)
    plot_bid_vs_tricks(data, ax4)

    # Plot 5: Player Comparison
    ax5 = fig.add_subplot(3, 2, 5)
    plot_player_comparison(data, ax5)

    # Plot 6: Underbid Pattern
    ax6 = fig.add_subplot(3, 2, 6)
    plot_underbid_pattern(data, ax6)

    plt.tight_layout()

    # Save
    output_path = 'plots/player_dynamics.png'
    Path('plots').mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")

    # Also create individual plots for detail
    # Game trajectory plot
    fig2, ax = plt.subplots(figsize=(12, 6))
    plot_player_trajectories(data, ax)
    plt.tight_layout()
    plt.savefig('plots/game_trajectory.png', dpi=150, bbox_inches='tight')
    print("Saved: plots/game_trajectory.png")

    # Head-to-head plots
    if 'h2h_matrix' in data:
        fig3, axes = plt.subplots(1, 3, figsize=(20, 5))

        plot_head_to_head_heatmap(data, axes[0])
        plot_h2h_grouped_bars(data, axes[1])
        plot_nemesis_chart(data, axes[2])

        plt.tight_layout()
        plt.savefig('plots/head_to_head.png', dpi=150, bbox_inches='tight')
        print("Saved: plots/head_to_head.png")

    # Games by player count
    fig4, ax = plt.subplots(figsize=(10, 6))
    plot_games_by_player_count(data, ax)
    plt.tight_layout()
    plt.savefig('plots/games_by_player_count.png', dpi=150, bbox_inches='tight')
    print("Saved: plots/games_by_player_count.png")

    # Bid error distribution
    fig5, ax = plt.subplots(figsize=(10, 6))
    plot_bid_error_distribution(data, ax)
    plt.tight_layout()
    plt.savefig('plots/bid_error_distribution.png', dpi=150, bbox_inches='tight')
    print("Saved: plots/bid_error_distribution.png")

    plt.close('all')
    print("\nDone! Check the plots/ folder.")


if __name__ == "__main__":
    main()
