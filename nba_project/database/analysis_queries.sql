-- Representative SQL queries used for exploratory analysis.

-- 1. Number of games and teams.
SELECT COUNT(*) AS game_count FROM games;
SELECT COUNT(*) AS team_count FROM teams;

-- 2. Overall home/away wins and home win percentage.
SELECT
    COUNT(*) AS total_games,
    SUM(home_team_wins) AS home_wins,
    COUNT(*) - SUM(home_team_wins) AS away_wins,
    ROUND(100.0 * SUM(home_team_wins) / COUNT(*), 2) AS home_win_percentage
FROM games;

-- 3. Average points and scoring difference.
SELECT
    ROUND(AVG(pts_home), 2) AS avg_home_points,
    ROUND(AVG(pts_away), 2) AS avg_away_points,
    ROUND(AVG(pts_home - pts_away), 2) AS avg_home_point_difference
FROM games;

-- 4. Home win percentage by season.
SELECT
    season,
    COUNT(*) AS games_played,
    ROUND(100.0 * SUM(home_team_wins) / COUNT(*), 2) AS home_win_percentage
FROM games
GROUP BY season
ORDER BY season;

-- 5. Join game records to team names (demonstrates relational database use).
SELECT
    g.game_id,
    g.game_date_est,
    home.nickname AS home_team,
    away.nickname AS away_team,
    g.pts_home,
    g.pts_away,
    g.home_team_wins
FROM games AS g
JOIN teams AS home ON g.home_team_id = home.team_id
JOIN teams AS away ON g.visitor_team_id = away.team_id
ORDER BY g.game_date_est, g.game_id
LIMIT 20;
