"""
Exploratory Data Analysis (EDA) and Dataset Understanding
FIFA World Cup 2026 Player Performance Dataset
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.environ['MPLCONFIGDIR'] = '/tmp/mplconfig'

# Set high-quality visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

DATA_PATH = "data/fifa_world_cup_2026_player_performance.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def load_and_inspect_data():
    df = pd.read_csv(DATA_PATH)
    n_rows, n_cols = df.shape
    
    # Feature categorization
    demographic_features = ['age', 'nationality', 'height_cm', 'weight_kg']
    player_characteristics = ['position', 'preferred_foot', 'club_name', 'market_value_eur', 'jersey_number']
    match_context = ['match_id', 'match_date', 'stadium', 'city', 'opponent_team', 'tournament_stage', 'match_result', 'goals_team', 'goals_opponent']
    offensive_stats = ['goals', 'assists', 'shots', 'shots_on_target', 'expected_goals_xg', 'expected_assists_xa', 
                       'key_passes', 'successful_passes', 'total_passes', 'pass_accuracy', 'dribbles_attempted', 
                       'successful_dribbles', 'crosses', 'successful_crosses', 'offsides']
    defensive_stats = ['tackles', 'interceptions', 'clearances', 'blocks', 'aerial_duels_won', 'aerial_duels_lost', 
                       'recoveries', 'defensive_actions', 'fouls_committed', 'fouls_suffered', 'yellow_cards', 'red_cards']
    goalkeeping_stats = ['saves', 'save_percentage', 'punches', 'clean_sheet', 'goals_conceded', 'penalty_saves']
    physical_stats = ['minutes_played', 'distance_covered_km', 'sprint_distance_km', 'top_speed_kmh', 'accelerations', 'decelerations', 'stamina_score']
    performance_indicators = ['offensive_contribution', 'defensive_contribution', 'possession_impact', 'pressure_resistance', 
                              'creativity_score', 'consistency_score', 'clutch_performance_score']
    tournament_level = ['total_goals_tournament', 'total_assists_tournament', 'total_minutes_tournament', 'player_of_match_awards', 'tournament_rating']
    target_candidates = ['player_rating', 'performance_score']

    metadata = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_players": int(df['player_id'].nunique()),
        "unique_matches": int(df['match_id'].nunique()),
        "unique_teams": int(df['team'].nunique()),
        "unused_substitutes_count": int((df['minutes_played'] == 0).sum()),
        "active_appearances_count": int((df['minutes_played'] > 0).sum()),
        "categories": {
            "demographic": demographic_features,
            "characteristics": player_characteristics,
            "match_context": match_context,
            "offensive": offensive_stats,
            "defensive": defensive_stats,
            "goalkeeping": goalkeeping_stats,
            "physical": physical_stats,
            "performance_indicators": performance_indicators,
            "tournament_level": tournament_level,
            "targets": target_candidates
        }
    }
    
    os.makedirs("report", exist_ok=True)
    with open("report/eda_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
        
    return df, metadata

def plot_rating_distributions(df):
    """Figure 1: Target distribution, bench versus active player split, and normality."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Subplot A: All rows (showing bench inflation at 0.0)
    sns.histplot(df['player_rating'], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("A. Full Dataset Rating Distribution\n(42.2% Bench Records at Rating = 0.0)")
    axes[0].set_xlabel("Player Rating (0 - 10)")
    axes[0].set_ylabel("Observation Frequency")
    axes[0].axvline(0.0, color='crimson', linestyle='--', label='Unused Subs (Rating=0)')
    axes[0].legend()
    
    # Subplot B: Active Players Only
    active = df[df['minutes_played'] > 0]
    sns.histplot(active['player_rating'], bins=25, kde=True, ax=axes[1], color="#2ca02c")
    mean_val = active['player_rating'].mean()
    median_val = active['player_rating'].median()
    axes[1].axvline(mean_val, color='blue', linestyle='-', label=f'Mean: {mean_val:.2f}')
    axes[1].axvline(median_val, color='darkorange', linestyle='--', label=f'Median: {median_val:.2f}')
    axes[1].axvline(7.0, color='red', linestyle=':', label='High Performance Threshold (>=7.0)')
    axes[1].set_title(f"B. Active Players (N={len(active):,})\nRealistic Quasi-Gaussian Match Rating")
    axes[1].set_xlabel("Player Rating (3.6 - 9.4)")
    axes[1].set_ylabel("Observation Frequency")
    axes[1].legend()
    
    # Subplot C: Q-Q Plot for active players
    stats.probplot(active['player_rating'], dist="norm", plot=axes[2])
    axes[2].set_title("C. Normal Q-Q Plot (Active Players)\nEvaluating Empirical Normality")
    axes[2].get_lines()[0].set_markerfacecolor('#2ca02c')
    axes[2].get_lines()[0].set_markeredgecolor('#2ca02c')
    axes[2].get_lines()[0].set_markersize(3.0)
    axes[2].get_lines()[1].set_color('red')
    
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "01_rating_distributions.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved: {fig_path}")

def plot_correlation_matrix(df):
    """Figure 2: Correlation heatmap of performance features for active players."""
    active = df[df['minutes_played'] > 0]
    
    selected_features = [
        'player_rating', 'goals', 'assists', 'shots', 'shots_on_target',
        'expected_goals_xg', 'expected_assists_xa', 'key_passes', 'successful_passes',
        'pass_accuracy', 'tackles', 'interceptions', 'clearances', 'recoveries',
        'distance_covered_km', 'top_speed_kmh', 'stamina_score',
        'offensive_contribution', 'defensive_contribution', 'possession_impact',
        'pressure_resistance', 'creativity_score', 'consistency_score'
    ]
    
    corr = active[selected_features].corr()
    
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-0.6, vmax=1.0, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, annot=False)
    plt.title("Correlation Heatmap of In-Match Statistics and Performance Indicators (Active Players)", pad=15)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "02_correlation_matrix.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved: {fig_path}")

def plot_positional_profiles(df):
    """Figure 3: Positional breakdowns of performance distributions."""
    active = df[df['minutes_played'] > 0]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Rating by position
    sns.boxplot(data=active, x='position', y='player_rating', ax=axes[0, 0], palette="Set2")
    axes[0, 0].set_title("A. Player Rating Distribution by Position")
    axes[0, 0].set_xlabel("Playing Position")
    axes[0, 0].set_ylabel("Match Rating")
    
    # Goals by position
    sns.barplot(data=active, x='position', y='goals', ax=axes[0, 1], palette="Set2", errorbar=None)
    axes[0, 1].set_title("B. Average Goals Scored per Match by Position")
    axes[0, 1].set_xlabel("Playing Position")
    axes[0, 1].set_ylabel("Average Goals")
    
    # Tackles by position
    sns.barplot(data=active, x='position', y='tackles', ax=axes[1, 0], palette="Set2", errorbar=None)
    axes[1, 0].set_title("C. Average Tackles Completed per Match by Position")
    axes[1, 0].set_xlabel("Playing Position")
    axes[1, 0].set_ylabel("Average Tackles")
    
    # Distance covered by position
    sns.boxplot(data=active, x='position', y='distance_covered_km', ax=axes[1, 1], palette="Set2")
    axes[1, 1].set_title("D. Distance Covered (km) by Position")
    axes[1, 1].set_xlabel("Playing Position")
    axes[1, 1].set_ylabel("Distance Covered (km)")
    
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "03_positional_profiles.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved: {fig_path}")

def plot_target_leakage_evidence(df):
    """Figure 4: Direct visual proof of target leakage and tournament lookahead leakage."""
    active = df[df['minutes_played'] > 0].sample(2000, random_state=42)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Scatter 1: performance_score vs player_rating (direct linear collinearity)
    sns.regplot(data=active, x='player_rating', y='performance_score', ax=axes[0],
                scatter_kws={'alpha': 0.3, 'color': '#1f77b4'}, line_kws={'color': 'red'})
    corr1 = active['player_rating'].corr(active['performance_score'])
    axes[0].set_title(f"A. Direct Leakage: Performance Score vs Player Rating\n(Pearson r = {corr1:.4f}, Exact Ratio ~ 10.0)")
    axes[0].set_xlabel("Player Rating")
    axes[0].set_ylabel("Performance Score (0-100)")
    
    # Scatter 2: tournament_rating vs player_rating (tournament-level future lookahead)
    sns.regplot(data=active, x='player_rating', y='tournament_rating', ax=axes[1],
                scatter_kws={'alpha': 0.3, 'color': '#2ca02c'}, line_kws={'color': 'darkred'})
    corr2 = active['player_rating'].corr(active['tournament_rating'])
    axes[1].set_title(f"B. Future Lookahead Leakage: Tournament Rating vs Match Rating\n(Pearson r = {corr2:.4f}, Aggregated Post-Tournament)")
    axes[1].set_xlabel("Individual Match Player Rating")
    axes[1].set_ylabel("Aggregated Tournament Rating")
    
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "04_target_leakage_evidence.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved: {fig_path}")

if __name__ == "__main__":
    print("Executing Exploratory Data Analysis & Feature Verification...")
    df, meta = load_and_inspect_data()
    print(f"Loaded {meta['n_rows']} rows, {meta['n_cols']} columns.")
    print(f"Unused Substitutes: {meta['unused_substitutes_count']} ({meta['unused_substitutes_count']/meta['n_rows']*100:.2f}%)")
    print(f"Active Appearances: {meta['active_appearances_count']} ({meta['active_appearances_count']/meta['n_rows']*100:.2f}%)")
    
    plot_rating_distributions(df)
    plot_correlation_matrix(df)
    plot_positional_profiles(df)
    plot_target_leakage_evidence(df)
    print("EDA Visualizations successfully saved.")
