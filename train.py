"""
Train XGBoost model for tennis serve success prediction.

Usage:
    python train.py --data <path-to-data-dir> --model-out <path-to-model-dir>
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna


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
    print(f"Creating features for up to {n_past_matches} past matches...")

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

            current_match_stats = {feat: match_data.loc[idx, feat] for feat in feature_cols}
            player_history[player_id].insert(0, current_match_stats)

    print("✓ Past match features created")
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
            'player1_serve_sucess': player1['serve_success'],
            'player2_id': player2['player_id'],
            'player2_country': player2.get('country_player', np.nan),
            'player2_rank': player2['rank'],
            'player2_serve_sucess': player2['serve_success'],
        }

        for col in all_stat_cols:
            match_row[f'player1_{col}'] = player1[col]
            match_row[f'player2_{col}'] = player2[col]

        if pd.notna(player1['serve_success']) and pd.notna(player2['serve_success']):
            match_row['success_line'] = player1['serve_success'] + player2['serve_success']
        else:
            match_row['success_line'] = np.nan

        matches.append(match_row)

    return pd.DataFrame(matches)


def mean_target_encode(train_data, test_data, cat_cols, target_col, smoothing=10):
    """Apply mean target encoding with smoothing."""
    encoded_train = train_data.copy()
    encoded_test = test_data.copy()

    global_mean = train_data[target_col].mean()
    encoding_map = {}

    for col in cat_cols:
        category_stats = train_data.groupby(col)[target_col].agg(['mean', 'count'])
        category_stats['smoothed_mean'] = (
                (category_stats['count'] * category_stats['mean'] + smoothing * global_mean) /
                (category_stats['count'] + smoothing)
        )

        encoding_map[col] = category_stats['smoothed_mean'].to_dict()

        encoded_train[col] = train_data[col].map(encoding_map[col]).fillna(global_mean).astype(float)
        encoded_test[col] = test_data[col].map(encoding_map[col]).fillna(global_mean).astype(float)

    return encoded_train, encoded_test, encoding_map, global_mean


def train_model(data_dir, model_out_dir, n_optuna_trials=10):
    """Main training pipeline."""
    data_path = Path(data_dir)
    model_path = Path(model_out_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("LOADING DATA")
    print("=" * 50)

    tournament_df = pd.read_csv(data_path / 'tournament.csv', sep = ';')
    player_df = pd.read_csv(data_path / 'player.csv', sep = ',')
    match_df = pd.read_csv(data_path / 'match.csv', sep = ';')

    print(f"Tournament shape: {tournament_df.shape}")
    print(f"Player shape: {player_df.shape}")
    print(f"Match shape: {match_df.shape}")

    # Clean matches with invalid serve_success
    print("\n" + "=" * 50)
    print("CLEANING MATCH DATA")
    print("=" * 50)

    bad_match_ids = match_df[
        (match_df['serve_success'] < 0) | (match_df['serve_success'] > 1)
        ]['match_id'].unique()

    match_df_clean = match_df[~match_df['match_id'].isin(bad_match_ids)].copy()
    print(f"Removed {len(match_df) - len(match_df_clean)} rows with invalid serve_success")

    # Process tournament data
    print("\n" + "=" * 50)
    print("PROCESSING TOURNAMENT DATA")
    print("=" * 50)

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

    # Train/test split by tournament
    print("\n" + "=" * 50)
    print("TRAIN/TEST SPLIT")
    print("=" * 50)

    unique_tournaments = tournament_filled['tour_id'].unique()
    train_tournaments, test_tournaments = train_test_split(
        unique_tournaments, test_size=0.25, random_state=42
    )

    print(f"Train tournaments: {len(train_tournaments)}")
    print(f"Test tournaments: {len(test_tournaments)}")

    # Create past match features
    print("\n" + "=" * 50)
    print("CREATING PAST MATCH FEATURES")
    print("=" * 50)

    match_with_history = create_past_match_features(match_df_clean.copy(), n_past_matches=5)

    # Clean problematic match_ids
    match_tours = match_with_history.groupby('match_id')['tour_id'].nunique()
    problematic = match_tours[match_tours > 1].index.tolist()
    match_clean = match_with_history[~match_with_history['match_id'].isin(problematic)].copy()

    print(f"Removed {len(match_with_history) - len(match_clean)} problematic matches")

    # Split and merge
    train_matches = match_clean[match_clean['tour_id'].isin(train_tournaments)].copy()
    test_matches = match_clean[match_clean['tour_id'].isin(test_tournaments)].copy()

    player_unique = player_df.drop_duplicates(subset=['player_id'], keep='first')
    train_tournament = tournament_filled[tournament_filled['tour_id'].isin(train_tournaments)].copy()
    test_tournament = tournament_filled[tournament_filled['tour_id'].isin(test_tournaments)].copy()

    train_merged = train_matches.merge(train_tournament, on='tour_id', how='left', suffixes=('', '_tour'))
    train_merged = train_merged.merge(player_unique, on='player_id', how='left', suffixes=('', '_player'))

    test_merged = test_matches.merge(test_tournament, on='tour_id', how='left', suffixes=('', '_tour'))
    test_merged = test_merged.merge(player_unique, on='player_id', how='left', suffixes=('', '_player'))

    # Restructure to one row per match
    print("\n" + "=" * 50)
    print("RESTRUCTURING DATA")
    print("=" * 50)

    train_final = restructure_to_one_row_per_match(train_merged)
    test_final = restructure_to_one_row_per_match(test_merged)

    print(f"Train: {train_final.shape[0]} matches")
    print(f"Test: {test_final.shape[0]} matches")

    # Split train into train/validation
    unique_train_tournaments = train_final['tour_id'].unique()
    train_tour, valid_tour = train_test_split(unique_train_tournaments, test_size=0.2, random_state=42)

    train_set = train_final[train_final['tour_id'].isin(train_tour)].copy()
    valid_set = train_final[train_final['tour_id'].isin(valid_tour)].copy()

    # Prepare features
    print("\n" + "=" * 50)
    print("PREPARING FEATURES")
    print("=" * 50)

    target_col = 'success_line'
    exclude_cols = [
        'match_id', 'tour_id', target_col,
        'player1_serve_sucess', 'player2_serve_sucess',
        'player1_success_rate', 'player2_success_rate',
        'player2_serve_success', 'player1_serve_success'
    ]

    categorical_cols = ['surface', 'country', 'player1_country', 'player2_country']

    all_cols = train_set.columns.tolist()
    feature_cols = [col for col in all_cols if col not in exclude_cols]

    print(f"Total features: {len(feature_cols)}")

    # Mean target encoding
    print("\n" + "=" * 50)
    print("MEAN TARGET ENCODING")
    print("=" * 50)

    train_encoded, valid_encoded, encoding_map, global_mean = mean_target_encode(
        train_set, valid_set, categorical_cols, target_col, smoothing=10
    )

    test_encoded = test_final.copy()
    for col in categorical_cols:
        test_encoded[col] = test_final[col].map(encoding_map[col]).fillna(global_mean).astype(float)

    # Prepare datasets
    X_train = train_encoded[feature_cols].fillna(0).reset_index(drop=True)
    y_train = train_encoded[target_col].reset_index(drop=True)

    X_valid = valid_encoded[feature_cols].fillna(0).reset_index(drop=True)
    y_valid = valid_encoded[target_col].reset_index(drop=True)

    X_test = test_encoded[feature_cols].fillna(0).reset_index(drop=True)
    y_test = test_encoded[target_col].reset_index(drop=True)

    # Remove NaN targets
    train_mask = ~y_train.isna()
    X_train, y_train = X_train[train_mask], y_train[train_mask]

    valid_mask = ~y_valid.isna()
    X_valid, y_valid = X_valid[valid_mask], y_valid[valid_mask]

    test_mask = ~y_test.isna()
    X_test, y_test = X_test[test_mask], y_test[test_mask]

    print(f"X_train shape: {X_train.shape}")
    print(f"X_valid shape: {X_valid.shape}")
    print(f"X_test shape: {X_test.shape}")

    # Hyperparameter optimization
    print("\n" + "=" * 50)
    print("HYPERPARAMETER OPTIMIZATION")
    print("=" * 50)

    def objective(trial):
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'tree_method': 'auto',
            'random_state': 42,
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        }

        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

        y_pred = model.predict(X_valid)
        rmse = np.sqrt(mean_squared_error(y_valid, y_pred))

        return rmse

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_optuna_trials, show_progress_bar=True)

    print(f"\nBest RMSE: {study.best_value:.6f}")
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Train final model
    print("\n" + "=" * 50)
    print("TRAINING FINAL MODEL")
    print("=" * 50)

    best_params = study.best_params.copy()
    best_params.update({
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'auto',
        'random_state': 42
    })

    final_model = xgb.XGBRegressor(**best_params)
    final_model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_valid, y_valid)], verbose=True)

    # Evaluate
    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    for X, y, name in [(X_train, y_train, "TRAIN"), (X_valid, y_valid, "VALIDATION"), (X_test, y_test, "TEST")]:
        y_pred = final_model.predict(X)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        print(f"\n{name}:")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  MAE:  {mae:.6f}")
        print(f"  R²:   {r2:.6f}")

    # Save model and metadata
    print("\n" + "=" * 50)
    print("SAVING MODEL")
    print("=" * 50)

    final_model.save_model(model_path / 'xgboost_model.json')

    metadata = {
        'feature_cols': feature_cols,
        'categorical_cols': categorical_cols,
        'encoding_map': encoding_map,
        'global_mean': global_mean,
        'target_col': target_col,
        'best_params': best_params
    }

    with open(model_path / 'metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)

    print(f"✓ Model saved to {model_path}")
    print("=" * 50)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train tennis serve success model')
    parser.add_argument('--data', required=True, help='Path to data directory')
    parser.add_argument('--model-out', required=True, help='Path to output model directory')
    parser.add_argument('--n-trials', type=int, default=10, help='Number of Optuna trials')

    args = parser.parse_args()

    train_model(args.data, args.model_out, args.n_trials)