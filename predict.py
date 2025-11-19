"""
Predict tennis serve success using trained XGBoost model.

Usage:
    python predict.py --data <path-to-data-dir> --model-in <path-to-model-dir>
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def parse_prize_money(value):
    """Convert prize money strings like '$5.9M' to numbers."""
    if pd.isnull(value):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)

    value_str = str(value).strip().upper()
    value_str = value_str.replace('$', '').replace('€', '').replace('£', '').replace(',', '')

    if '+' in value_str:
        value_str = value_str.split('+')[0]

    try:
        if 'M' in value_str:
            return float(value_str.replace('M', '')) * 1_000_000
        elif 'K' in value_str:
            return float(value_str.replace('K', '')) * 1_000
        else:
            return float(value_str)
    except (ValueError, TypeError):
        return 0.0


def create_past_match_features(match_data, n_past_matches=5):
    """Create features from past matches for each player in each tournament."""
    match_data = match_data.sort_values(['tour_id', 'tour_round', 'match_id']).reset_index(drop=True)

    feature_cols = ['stat_a', 'stat_b', 'stat_c', 'stat_d', 'stat_e',
                    'stat_g', 'stat_j', 'stat_q', 'serve_success']

    for i in range(1, n_past_matches + 1):
        for feat in feature_cols:
            match_data[f'{feat}_past_{i}'] = np.nan

    for tour_id, tour_group in match_data.groupby('tour_id'):
        player_history = {}

        for idx in tour_group.index:
            player_id = match_data.loc[idx, 'player_id']
            current_round = match_data.loc[idx, 'tour_round']

            if current_round == 1:
                continue

            if player_id in player_history:
                past_matches = player_history[player_id]

                for i, past_match in enumerate(past_matches[:n_past_matches], 1):
                    for feat in feature_cols:
                        match_data.loc[idx, f'{feat}_past_{i}'] = past_match.get(feat, np.nan)

            if player_id not in player_history:
                player_history[player_id] = []

            # Use NaN for serve_success if not available (prediction mode)
            current_match_stats = {}
            for feat in feature_cols:
                if feat == 'serve_success' and pd.isna(match_data.loc[idx, feat]):
                    current_match_stats[feat] = np.nan
                else:
                    current_match_stats[feat] = match_data.loc[idx, feat]

            player_history[player_id].insert(0, current_match_stats)

    return match_data


def restructure_to_one_row_per_match(df):
    """Convert 2-row-per-match format to 1-row-per-match format."""
    df_sorted = df.sort_values(['match_id', 'player_id']).reset_index(drop=True)

    matches = []
    stat_cols = ['stat_a', 'stat_b', 'stat_c', 'stat_d', 'stat_e',
                 'stat_g', 'stat_j', 'stat_q', 'serve_success']
    past_cols = [col for col in df.columns if '_past_' in col]
    all_stat_cols = stat_cols + past_cols

    for match_id, group in df_sorted.groupby('match_id'):
        if len(group) != 2:
            continue

        player1 = group.iloc[0]
        player2 = group.iloc[1]

        match_row = {
            'match_id': match_id,
            'tour_id': player1['tour_id'],
            'tour_round': player1['tour_round'],
            'surface': player1['surface'],
            'tournament_rank': player1['tournament_rank'],
            'country': player1['country'],
            'prize_money': player1['prize_money'],
            'latitude': player1['latitude'],
            'longitude': player1['longitude'],
            'player1_id': player1['player_id'],
            'player1_country': player1.get('country_player', np.nan),
            'player1_rank': player1['rank'],
            'player1_serve_sucess': player1.get('serve_success', np.nan),
            'player2_id': player2['player_id'],
            'player2_country': player2.get('country_player', np.nan),
            'player2_rank': player2['rank'],
            'player2_serve_sucess': player2.get('serve_success', np.nan),
        }

        for col in all_stat_cols:
            match_row[f'player1_{col}'] = player1[col]
            match_row[f'player2_{col}'] = player2[col]

        matches.append(match_row)

    return pd.DataFrame(matches)


def predict(data_dir, model_dir):
    """Main prediction pipeline."""
    data_path = Path(data_dir)
    model_path = Path(model_dir)

    # Load model and metadata
    model = xgb.XGBRegressor()
    model.load_model(model_path / 'xgboost_model.json')

    with open(model_path / 'metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)

    feature_cols = metadata['feature_cols']
    categorical_cols = metadata['categorical_cols']
    encoding_map = metadata['encoding_map']
    global_mean = metadata['global_mean']

    # Load data
    tournament_df = pd.read_csv(data_path / 'tournament.csv', sep = ';')
    player_df = pd.read_csv(data_path / 'player.csv', sep =',')
    match_df = pd.read_csv(data_path / 'match.csv', sep = ';')

    # Process tournament data
    tournament_unique = tournament_df.drop_duplicates(subset=['tour_id'], keep='first')
    tournament_filled = tournament_unique.copy()

    tournament_filled['prize_money'] = tournament_filled['prize_money'].apply(parse_prize_money)

    # Fill missing values
    prize_by_country_rank = tournament_filled.groupby(['country', 'tournament_rank'])['prize_money'].mean()
    for idx in tournament_filled[tournament_filled['prize_money'].isnull()].index:
        country = tournament_filled.loc[idx, 'country']
        rank = tournament_filled.loc[idx, 'tournament_rank']
        if (country, rank) in prize_by_country_rank.index:
            fill_value = prize_by_country_rank[(country, rank)]
            if not pd.isnull(fill_value):
                tournament_filled.loc[idx, 'prize_money'] = fill_value

    lon_by_country = tournament_filled.groupby('country')['longitude'].mean()
    lat_by_country = tournament_filled.groupby('country')['latitude'].mean()

    for idx in tournament_filled[tournament_filled['longitude'].isnull()].index:
        country = tournament_filled.loc[idx, 'country']
        if country in lon_by_country.index:
            fill_value = lon_by_country[country]
            if not pd.isnull(fill_value):
                tournament_filled.loc[idx, 'longitude'] = fill_value

    for idx in tournament_filled[tournament_filled['latitude'].isnull()].index:
        country = tournament_filled.loc[idx, 'country']
        if country in lat_by_country.index:
            fill_value = lat_by_country[country]
            if not pd.isnull(fill_value):
                tournament_filled.loc[idx, 'latitude'] = fill_value

    # Create past match features (note: serve_success may be NaN in prediction)
    match_with_history = create_past_match_features(match_df.copy(), n_past_matches=5)

    # Clean problematic match_ids
    match_tours = match_with_history.groupby('match_id')['tour_id'].nunique()
    problematic = match_tours[match_tours > 1].index.tolist()
    match_clean = match_with_history[~match_with_history['match_id'].isin(problematic)].copy()

    # Merge with tournament and player data
    player_unique = player_df.drop_duplicates(subset=['player_id'], keep='first')

    merged = match_clean.merge(tournament_filled, on='tour_id', how='left', suffixes=('', '_tour'))
    merged = merged.merge(player_unique, on='player_id', how='left', suffixes=('', '_player'))

    # Restructure to one row per match
    final_df = restructure_to_one_row_per_match(merged)

    # Apply encoding to categorical features
    encoded_df = final_df.copy()
    for col in categorical_cols:
        encoded_df[col] = final_df[col].map(encoding_map[col]).fillna(global_mean).astype(float)

    # Prepare features
    X_pred = encoded_df[feature_cols].fillna(0)

    # Make predictions
    predictions = model.predict(X_pred)

    # Output results
    print("match_id,prediction")
    for match_id, pred in zip(encoded_df['match_id'], predictions):
        print(f"{match_id},{pred:.1f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict tennis serve success')
    parser.add_argument('--data', required=True, help='Path to data directory')
    parser.add_argument('--model-in', required=True, help='Path to model directory')

    args = parser.parse_args()

    predict(args.data, args.model_in)