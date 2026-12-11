-- PostgreSQL schema for the NBA prediction project.
-- Run this in pgAdmin's Query Tool before importing the CSV files.

CREATE TABLE IF NOT EXISTS teams (
    team_id BIGINT PRIMARY KEY,
    league_id BIGINT,
    min_year INTEGER,
    max_year INTEGER,
    abbreviation VARCHAR(10),
    nickname VARCHAR(100),
    yearfounded INTEGER,
    city VARCHAR(100),
    arena VARCHAR(150),
    arenacapacity NUMERIC(10, 2),
    owner VARCHAR(200),
    generalmanager VARCHAR(200),
    headcoach VARCHAR(200),
    dleagueaffiliation VARCHAR(150)
);

CREATE TABLE IF NOT EXISTS games (
    game_id BIGINT PRIMARY KEY,
    game_date_est DATE NOT NULL,
    game_status_text VARCHAR(30),
    home_team_id BIGINT NOT NULL REFERENCES teams(team_id),
    visitor_team_id BIGINT NOT NULL REFERENCES teams(team_id),
    season INTEGER,
    pts_home NUMERIC(6, 1),
    fg_pct_home NUMERIC(6, 4),
    ft_pct_home NUMERIC(6, 4),
    fg3_pct_home NUMERIC(6, 4),
    ast_home NUMERIC(6, 1),
    reb_home NUMERIC(6, 1),
    pts_away NUMERIC(6, 1),
    fg_pct_away NUMERIC(6, 4),
    ft_pct_away NUMERIC(6, 4),
    fg3_pct_away NUMERIC(6, 4),
    ast_away NUMERIC(6, 1),
    reb_away NUMERIC(6, 1),
    home_team_wins INTEGER NOT NULL CHECK (home_team_wins IN (0, 1)),
    CHECK (home_team_id <> visitor_team_id)
);

-- After importing the CSVs through pgAdmin, verify the database:
-- SELECT COUNT(*) FROM teams; -- expected: 30
-- SELECT COUNT(*) FROM games; -- expected: 29627
