# Modeling Tennis Serve Success

## Introduction

The trading department has discovered a new market where player's serve
success in the tennis match is traded. Since the market is fairly new, traders
expect that there is a profit opportunity. While tennis traders are
confident enough in estimating fair price for the match winners, they do not
have enough experience with estimating serve success of tennis players.

Fortunately, one of the traders remembers that Quants were discussing a brand
new tennis dataset which was recently acquired and is ready for modeling.

## Market Description

Market is called "Serve Success" and is available for trading on tennis matches
in the prematch phase (before the start of the match). For each match, it is possible
to bet over/under on given serve success line.

For example, the market for final match of Rolland Garros 2022 between Nadal
and Ruud looks like this:

Event: Nadal vs Ruud
Market: Match Serve Success
Line: 124%
Over Odds (>): 1.9
Under Odds (=<): 1.9

After the match is over, realized serve success rate is calculated as a sum of serve
rates of each player. Let's imagine that Nadal served 67 times and won 47 of the
balls while Ruud served 57 times and won 34 times. Then
```
Serve Success = 47 / 67 + 34 / 57 = 129.8 %
```
Thus, traders placing trades on Over line would win 0.9$ for each 1$ traded
in this case.

## Dataset

The dataset contains the following tables:

* `match.csv` - contains match statistics such that each row represents data for
  single player in given match
* `player.csv` - contains metadata for each player
* `tournament.csv` - contains metadata for each tournament

## Goal

The output of your modeling efforts should contain at least:

1. `Solution.md` providing high level overview of your solution and
   answering the following questions:
   * Overview of modeling techniques you have considered
   * Quantitative evaluation of the chosen model and its performance and
     discussion of its pros and cons
   * Your opinion whether the model can be used in production for trading; in case
     you do not recommend deployment into production please provide the list of steps
     required before the model can be used for trading

2. Executable `train.py` which can be used to train the model and store it on disk

> `python train.py --data <path-to-data-dir> --model-out <path-to-model>`

3. Executable `predict.py` which can be used to predict from the already trained model for
   serve success (the predictions should be printed to stdout)

> `python predict.py --data <path-to-data-dir> --model-in <path-to-model>`
```
match_id,prediction
88,141.3
3,114.7
...
413,94.5
```

Note that `serve_success` data might not be available at the time of prediction.

4. Project Python version and dependencies pin via `requirements.txt`
   or [poetry](https://python-poetry.org/) in `pyproject.toml`

There are no other requirements on usage of particular frameworks, libraries,
project structure etc. For the purposes of development, assume that you
are working on a production quality project and you have to take into consideration
everything it involves - your colleagues
reviewing the project and eventually contributing themselves, the model
predictions will be used to trade real money etc. In case you are using a Jupyter
Notebook for data exploration, please attach it in your solution. In case you are working
with categorical features, ensure that you are handling correctly the situation when
category available during training is not available in production deployment and the other way
around.

After you are done, the following script should be working:

```
#!/bin/bash -e
python3 -m venv /tmp/score_success_model
source /tmp/score_success_model/bin/activate
pip install -r requirements.txt
# assuming you are in project root directory, i.e. where task.md is located
python train.py data/ --model-out model/
python predict.py data/ --model-in model/ > predictions.txt
```

Mail us your solution as a single archive (e.g. `.tar`) file.


## Tips & Tricks

The assignment should take you approximately 4-6 hours. Consider spending a significant
amount of time understanding the problem before writing code and training the model.

Feel free to ask us any questions, particularly if you are suspicious that the assignment is not
clear or even misleading.
