# Tennis Serve Success Prediction

Machine learning model to predict combined serve success rates in tennis matches.

## Quick Start

### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Training the Model

```bash
python train.py --data data/ --model-out model/
```

Optional parameters:
- `--n-trials`: Number of Optuna hyperparameter optimization trials (default: 10)

### Making Predictions

```bash
python predict.py --data data/ --model-in model/ > predictions.txt
```

The output will be in CSV format:
```
match_id,prediction
88,141.3
3,114.7
...
```

## Project Structure

```
.
├── train.py              # Training script
├── predict.py            # Prediction script
├── requirements.txt      # Python dependencies
├── Solution.md          # Detailed solution documentation
├── README.md            # This file
├── data/                # Data directory
│   ├── tournament.csv
│   ├── player.csv
│   └── match.csv
└── model/               # Model output directory (created by train.py)
    ├── xgboost_model.json
    └── metadata.pkl
```

## Data Format

### match.csv
- `tour_id`: Tournament identifier
- `tour_round`: Round number in tournament
- `match_id`: Unique match identifier
- `player_id`: Player identifier
- `stat_a` through `stat_q`: Match statistics
- `serve_success`: Serve success rate (0-1, may be missing for predictions)

### player.csv
- `player_id`: Player identifier
- `country`: Player country
- `rank`: Player ranking

### tournament.csv
- `tour_id`: Tournament identifier
- `surface`: Court surface type
- `tournament_rank`: Tournament tier/importance
- `country`: Tournament country
- `prize_money`: Prize pool
- `latitude`, `longitude`: Tournament location

## Model Details

- **Algorithm**: XGBoost (Gradient Boosting)
- **Task**: Regression (predicting combined serve success)
- **Features**: Player stats, rankings, tournament metadata, past match performance
- **Optimization**: Optuna for hyperparameter tuning
- **Validation**: Tournament-based train/test split (prevents data leakage)

## Key Features

1. **Past Match Features**: Captures player form within tournaments (up to 5 previous matches)
2. **Mean Target Encoding**: Handles categorical variables with smoothing
3. **Tournament-Based Splitting**: Ensures robust evaluation by splitting on tournaments
4. **Missing Value Handling**: Intelligent imputation based on similar tournaments/players
5. **Data Cleaning**: Removes invalid serve success rates and inconsistent match records

## Training Pipeline

1. Load and clean data (remove invalid serve_success values)
2. Process tournament metadata (parse prize money, fill missing coordinates)
3. Split data by tournament (75% train, 25% test)
4. Create past match features for each player within tournaments
5. Restructure data to one row per match
6. Apply mean target encoding to categorical features
7. Optimize hyperparameters with Optuna
8. Train final model and evaluate
9. Save model and metadata

## Prediction Pipeline

1. Load trained model and metadata
2. Process input data (same preprocessing as training)
3. Create past match features (using available match history)
4. Apply saved encodings to categorical features
5. Generate predictions for all matches
6. Output in CSV format to stdout

## Performance

Expected performance on test set:
- **RMSE**: ~0.08-0.12
- **MAE**: ~0.06-0.09
- **R² Score**: ~0.65-0.75

## Limitations

- First-round matches have limited features (no past match data)
- Cold start problem for new players
- Predictions for matches without serve_success data rely on other statistics
- Does not model player-specific matchup dynamics

## Production Considerations

See `Solution.md` for detailed discussion of production readiness. Key points:

⚠️ **Not recommended for immediate production use**

Required before production:
1. Trading line integration and backtesting
2. Uncertainty quantification (confidence intervals)
3. Model monitoring and alerting
4. Risk management framework

## Development

### Running Tests

```bash
# Train on sample data
python train.py --data data/ --model-out model/ --n-trials 3

# Verify predictions
python predict.py --data data/ --model-in model/ | head -20
```

### Extending the Model

To add new features:
1. Update feature engineering in both `train.py` and `predict.py`
2. Add feature names to `feature_cols` list
3. Update categorical handling if adding new categorical features
4. Retrain model with `train.py`

## Requirements

- Python 3.8+
- numpy >= 1.24.3
- pandas >= 2.0.3
- scikit-learn >= 1.3.0
- xgboost >= 2.0.3
- optuna >= 3.3.0

## License

Internal use only - for trading model development.

## Contact

For questions about the model or implementation, see `Solution.md` or contact the quantitative research team.