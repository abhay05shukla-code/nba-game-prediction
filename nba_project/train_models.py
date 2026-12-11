"""Predict NBA game outcomes using only information available before each game."""
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
WINDOW = 10


def pct(values, default=0.5):
    return float(np.mean(values)) if len(values) else default


def mean(values, default=0.0):
    return float(np.mean(values)) if len(values) else default


def build_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build pre-game rolling features; games on the same date cannot see each other."""
    games = games.copy()
    games["GAME_DATE_EST"] = pd.to_datetime(games["GAME_DATE_EST"])
    games = games.sort_values(["GAME_DATE_EST", "GAME_ID"]).reset_index(drop=True)

    overall = defaultdict(lambda: deque(maxlen=WINDOW))  # (win, point differential)
    home_only = defaultdict(lambda: deque(maxlen=WINDOW))  # home wins
    away_only = defaultdict(lambda: deque(maxlen=WINDOW))  # away wins
    last_played = {}
    feature_rows = []

    for game_date, day_games in games.groupby("GAME_DATE_EST", sort=True):
        day_updates = []
        for row in day_games.itertuples(index=False):
            h, a = int(row.HOME_TEAM_ID), int(row.VISITOR_TEAM_ID)
            h_hist, a_hist = overall[h], overall[a]
            h_home, a_away = home_only[h], away_only[a]

            h_win_pct = pct([x[0] for x in h_hist])
            a_win_pct = pct([x[0] for x in a_hist])
            h_point_diff = mean([x[1] for x in h_hist])
            a_point_diff = mean([x[1] for x in a_hist])
            h_home_pct = pct(h_home)
            a_away_pct = pct(a_away)

            h_rest = min((game_date - last_played[h]).days, 14) if h in last_played else 7
            a_rest = min((game_date - last_played[a]).days, 14) if a in last_played else 7

            feature_rows.append({
                "GAME_DATE_EST": game_date,
                "GAME_ID": int(row.GAME_ID),
                "HOME_TEAM_ID": h,
                "VISITOR_TEAM_ID": a,
                "HOME_TEAM_WINS": int(row.HOME_TEAM_WINS),
                "home_recent_win_pct": h_win_pct,
                "away_recent_win_pct": a_win_pct,
                "recent_win_pct_diff": h_win_pct - a_win_pct,
                "home_recent_point_diff": h_point_diff,
                "away_recent_point_diff": a_point_diff,
                "recent_point_diff_gap": h_point_diff - a_point_diff,
                "home_prior_home_win_pct": h_home_pct,
                "away_prior_away_win_pct": a_away_pct,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "rest_days_diff": h_rest - a_rest,
                "home_prior_games": len(h_hist),
                "away_prior_games": len(a_hist),
            })

            home_win = int(row.HOME_TEAM_WINS)
            point_diff = float(row.PTS_home - row.PTS_away)
            day_updates.append((h, a, home_win, point_diff))

        # Update histories only after every game on this date has received its features.
        for h, a, home_win, point_diff in day_updates:
            overall[h].append((home_win, point_diff))
            overall[a].append((1 - home_win, -point_diff))
            home_only[h].append(home_win)
            away_only[a].append(1 - home_win)
            last_played[h] = game_date
            last_played[a] = game_date

    return pd.DataFrame(feature_rows)


def load_data_from_postgres():
    """Load the modeling data and team names from the PostgreSQL database."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Set it to your PostgreSQL connection URL; "
            "see the Database setup section in README.md."
        )

    engine = create_engine(database_url)
    games_query = text("""
        SELECT
            game_date_est AS "GAME_DATE_EST",
            game_id AS "GAME_ID",
            home_team_id AS "HOME_TEAM_ID",
            visitor_team_id AS "VISITOR_TEAM_ID",
            pts_home AS "PTS_home",
            pts_away AS "PTS_away",
            home_team_wins AS "HOME_TEAM_WINS"
        FROM games
        ORDER BY game_date_est, game_id
    """)
    teams_query = text("""
        SELECT team_id AS "TEAM_ID", nickname AS "NICKNAME"
        FROM teams
    """)

    try:
        with engine.connect() as connection:
            games = pd.read_sql_query(games_query, connection)
            teams = pd.read_sql_query(teams_query, connection)
    except Exception as exc:
        raise RuntimeError(
            "Could not read the games and teams tables from PostgreSQL. "
            "Check that PostgreSQL is running, DATABASE_URL is correct, "
            "and both tables have been imported."
        ) from exc
    finally:
        engine.dispose()

    return games, teams


def main():
    games, teams = load_data_from_postgres()
    required = {"GAME_DATE_EST", "GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID",
                "PTS_home", "PTS_away", "HOME_TEAM_WINS"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = build_features(games)
    feature_cols = [c for c in data.columns if c not in {
        "GAME_DATE_EST", "GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID", "HOME_TEAM_WINS"
    }]

    # Split by date (not random rows), so later games are held out for testing.
    unique_dates = np.sort(data["GAME_DATE_EST"].unique())
    cutoff_idx = int(len(unique_dates) * 0.80)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_idx])
    train = data[data["GAME_DATE_EST"] < cutoff_date].copy()
    test = data[data["GAME_DATE_EST"] >= cutoff_date].copy()
    X_train, y_train = train[feature_cols], train["HOME_TEAM_WINS"]
    X_test, y_test = test[feature_cols], test["HOME_TEAM_WINS"]

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                              random_state=42, n_jobs=-1)),
        ]),
    }

    rows, prediction_data = [], test[["GAME_DATE_EST", "GAME_ID", "HOME_TEAM_ID",
                                      "VISITOR_TEAM_ID", "HOME_TEAM_WINS"]].copy()
    prediction_data["baseline_home_win_prediction"] = 1
    prediction_data["baseline_correct"] = prediction_data["HOME_TEAM_WINS"] == 1
    baseline_pred = np.ones(len(y_test), dtype=int)
    rows.append({
        "Model": "Always Predict Home Win (Baseline)",
        "Accuracy": accuracy_score(y_test, baseline_pred),
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "ROC_AUC": np.nan,
    })
    team_names = teams.set_index("TEAM_ID")["NICKNAME"].to_dict()
    prediction_data["HOME_TEAM_NAME"] = prediction_data["HOME_TEAM_ID"].map(team_names)
    prediction_data["AWAY_TEAM_NAME"] = prediction_data["VISITOR_TEAM_ID"].map(team_names)
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, prob),
        })
        safe_name = name.lower().replace(" ", "_")
        prediction_data[f"{safe_name}_prediction"] = pred
        prediction_data[f"{safe_name}_home_win_probability"] = prob
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
        ax.set_title(f"{name} – Test Set")
        fig.tight_layout()
        fig.savefig(OUT / f"{safe_name}_confusion_matrix.png", dpi=160)
        plt.close(fig)

    baseline_accuracy = accuracy_score(y_test, baseline_pred)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "model_metrics.csv", index=False)
    prediction_data.to_csv(OUT / "test_predictions.csv", index=False)
    data.to_csv(OUT / "engineered_features.csv", index=False)

    # Metrics chart
    plot_metrics = metrics[metrics["Model"] != "Always Predict Home Win (Baseline)"]
    plot_metrics = plot_metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
    ax = plot_metrics.T.plot(kind="bar", figsize=(9, 5), ylim=(0, 1), rot=0)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance on Chronological Test Set")
    ax.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png", dpi=160)
    plt.close()

    # Random Forest feature importance
    rf = models["Random Forest"].named_steps["model"]
    importance = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
    importance.to_csv(OUT / "feature_importance.csv", header=["importance"])
    ax = importance.tail(12).plot(kind="barh", figsize=(8, 5))
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest – Most Important Features")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close()

    print("Data source: PostgreSQL database (games joined to teams for team names)")
    print(f"Rows/features: {len(data):,} games, {len(feature_cols)} features")
    print(f"Training: {len(train):,} games | {train.GAME_DATE_EST.min().date()} to {train.GAME_DATE_EST.max().date()}")
    print(f"Testing:  {len(test):,} games | {test.GAME_DATE_EST.min().date()} to {test.GAME_DATE_EST.max().date()}")
    print(f"Test cutoff date: {cutoff_date.date()}")
    print(f"Always predict home win baseline accuracy: {baseline_accuracy:.4f}")
    print("\nModel metrics:")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved outputs to: {OUT}")


if __name__ == "__main__":
    main()
