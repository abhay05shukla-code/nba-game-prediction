# Predicting NBA Game Outcomes Using Historical Team Performance

## Project overview

This individual project investigates whether historical team performance and home-court advantage can help predict the winner of an NBA game. It uses PostgreSQL for data storage and SQL-based exploration, then connects Python to PostgreSQL to build historical features, train machine-learning models, and evaluate predictions.

The models compared are Logistic Regression and Random Forest. Both are evaluated against a baseline that always predicts a home-team win.

## Project structure

```text
nba-game-prediction/
├── README.md
└── nba_project/
    ├── data/
    │   ├── games_clean.csv
    │   └── teams.csv
    ├── database/
    │   ├── schema.sql
    │   └── analysis_queries.sql
    ├── results/
    │   ├── engineered_features.csv
    │   ├── feature_importance.csv
    │   ├── feature_importance.png
    │   ├── logistic_regression_confusion_matrix.png
    │   ├── model_comparison.png
    │   ├── model_metrics.csv
    │   ├── random_forest_confusion_matrix.png
    │   └── test_predictions.csv
    ├── train_models.py
    └── requirements.txt
```

## Data source and cleaning

The game and team data come from the Hugging Face dataset [`davdsdfd/nba-games`](https://huggingface.co/datasets/davdsdfd/nba-games).

- Cleaned game data: 29,627 games.
- Team data: 30 teams.
- The cleaning process removed records with missing home/away statistics and repeated game IDs.
- Review the dataset's license and terms on its source page before redistributing the data.

## Database setup

The project uses PostgreSQL and a database named `nba_prediction`.

1. Install PostgreSQL and a database client such as pgAdmin.
2. Create a database named `nba_prediction` (or choose another name and use that name in your connection URL).
3. Open the database's Query Tool and run `database/schema.sql` to create the `teams` and `games` tables.
4. Import `data/teams.csv` into the `teams` table and `data/games_clean.csv` into the `games` table. In pgAdmin's Import/Export Data tool, enable the CSV header option and match each CSV column to its corresponding table column.
5. Run the queries in `database/analysis_queries.sql` to reproduce the SQL exploration and verify the imported data.

Expected verification counts:
- `teams`: 30 rows.
- `games`: 29,627 rows.

The schema connects each game to its home and visiting teams through foreign keys. The analysis queries include aggregations by season, home/away win statistics, scoring differences, and joins that retrieve team names for game records.

## Python environment and database connection

Use Python 3.10 or newer. Open a terminal and change into this project directory (the directory containing `train_models.py`).

Create and activate a virtual environment if desired:

```bash
python -m venv .venv
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the PostgreSQL connection URL as an environment variable. Replace `YOUR_USERNAME` and `YOUR_PASSWORD` with the credentials for **your own local PostgreSQL installation**. Do not share or commit your password.

macOS/Linux:

```bash
export DATABASE_URL='postgresql+psycopg2://YOUR_USERNAME:YOUR_PASSWORD@localhost:5432/nba_prediction'
```

Windows PowerShell:

```powershell
$env:DATABASE_URL = 'postgresql+psycopg2://YOUR_USERNAME:YOUR_PASSWORD@localhost:5432/nba_prediction'
```

If your PostgreSQL host, port, or database name differs, update those parts of the URL. If your password contains special characters, they may need URL encoding.

## Run the analysis

After PostgreSQL is running, the tables are populated, dependencies are installed, and `DATABASE_URL` is set, run:

```bash
python train_models.py
```

The script connects to PostgreSQL using SQLAlchemy and retrieves the modeling columns from `games` and team names from `teams`. The CSV files are used to make database setup reproducible; model training reads from PostgreSQL.

The script builds features using each team's previous 10 games, including recent win percentage, recent point differential, prior home/away performance, and rest days. Only games played before the current game's date are used. Games from the same date are processed together so one game cannot contribute information to another game on that date.

The data is split chronologically by unique game dates: the earliest 80% of dates are used for training and the latest 20% for testing.

## Results and evaluation

The target variable is `HOME_TEAM_WINS` (1 means the home team won; 0 means the away team won). The baseline always predicts a home-team win. Model performance is measured using accuracy, precision, recall, F1-score, and ROC-AUC.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always predict home win (baseline) | 55.67% | — | — | — | — |
| Logistic Regression | 62.46% | 63.35% | 77.29% | 69.63% | 66.67% |
| Random Forest | 62.01% | 63.30% | 75.57% | 68.89% | 65.18% |

Logistic Regression performed slightly better than Random Forest across the reported metrics. Its accuracy was approximately 6.80 percentage points higher than the baseline. The results show modest predictive ability and should not be interpreted as reliable certainty for individual games.

## Generated outputs

The script writes the following files to `results/`:

- `model_metrics.csv` — baseline and model evaluation metrics.
- `test_predictions.csv` — test-set predictions and home-win probabilities, including team names.
- `engineered_features.csv` — game-level historical features.
- `model_comparison.png` — model performance comparison chart.
- `feature_importance.png` and `feature_importance.csv` — Random Forest feature importance.
- `logistic_regression_confusion_matrix.png` — Logistic Regression confusion matrix.
- `random_forest_confusion_matrix.png` — Random Forest confusion matrix.

## Methodological and data limitations

The dataset contains historical game-level statistics but does not include every factor that can affect an NBA result, such as player injuries, lineup changes, or complete roster context. Team strength and playing conditions can also change over time. Feature importance indicates predictive association in the fitted model; it does not establish that a feature causes a win.
