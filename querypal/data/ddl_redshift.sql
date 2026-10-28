-- EduTest analytics warehouse. Redshift stand-in on PostgreSQL 16: denormalized, no foreign keys.
-- DISTKEY and SORTKEY are comments here. A real Redshift deploy would turn them into table attributes.
-- Loaded nightly: the facts hold data up to yesterday (2026-10-27), one day behind MySQL.
DROP TABLE IF EXISTS fact_response;
DROP TABLE IF EXISTS fact_attempt;
DROP TABLE IF EXISTS daily_org_usage;
DROP TABLE IF EXISTS proctoring_events;
DROP TABLE IF EXISTS candidate_funnel;
DROP TABLE IF EXISTS dim_date;

-- fiscal_year is the calendar year in which the fiscal year starts (starts April 1). fiscal_quarter 1 = Apr to Jun.
-- DISTSTYLE ALL, SORTKEY(date_key)
CREATE TABLE dim_date (
  date_key INT PRIMARY KEY,
  date DATE NOT NULL,
  year INT NOT NULL,
  quarter INT NOT NULL,
  month INT NOT NULL,
  month_name TEXT NOT NULL,
  day_of_month INT NOT NULL,
  day_of_week INT NOT NULL,
  day_name TEXT NOT NULL,
  is_weekend BOOLEAN NOT NULL,
  fiscal_year INT NOT NULL,
  fiscal_quarter INT NOT NULL
);

-- DISTKEY(organization_id), SORTKEY(date_key)
CREATE TABLE fact_attempt (
  attempt_id INT NOT NULL,
  date_key INT NOT NULL,
  organization_id INT NOT NULL,
  org_type TEXT NOT NULL,
  org_region TEXT NOT NULL,
  user_id INT NOT NULL,
  test_id INT NOT NULL,
  test_subject TEXT NOT NULL,
  attempt_no INT NOT NULL,
  started_at TIMESTAMP NOT NULL,
  completed_at TIMESTAMP NOT NULL,
  duration_sec INT NOT NULL,
  num_questions INT NOT NULL,
  num_correct INT NOT NULL,
  score NUMERIC(5,1) NOT NULL,
  passed BOOLEAN NOT NULL,
  proctored BOOLEAN NOT NULL
);

-- DISTKEY(organization_id), SORTKEY(date_key)
CREATE TABLE fact_response (
  response_id BIGINT NOT NULL,
  attempt_id INT NOT NULL,
  date_key INT NOT NULL,
  organization_id INT NOT NULL,
  org_type TEXT NOT NULL,
  user_id INT NOT NULL,
  test_id INT NOT NULL,
  question_id INT NOT NULL,
  subject TEXT NOT NULL,
  question_difficulty NUMERIC(6,3) NOT NULL,
  is_correct BOOLEAN NOT NULL,
  time_spent_sec INT NOT NULL
);

-- Grain: one row per organization per day (by attempt start date). DISTKEY(organization_id), SORTKEY(date_key)
CREATE TABLE daily_org_usage (
  date_key INT NOT NULL,
  organization_id INT NOT NULL,
  org_type TEXT NOT NULL,
  attempts_started INT NOT NULL,
  attempts_completed INT NOT NULL,
  active_users INT NOT NULL,
  avg_score NUMERIC(5,1) NULL,
  total_minutes INT NOT NULL
);

-- DISTKEY(organization_id), SORTKEY(date_key)
CREATE TABLE proctoring_events (
  event_id INT NOT NULL,
  attempt_id INT NOT NULL,
  date_key INT NOT NULL,
  organization_id INT NOT NULL,
  user_id INT NOT NULL,
  test_id INT NOT NULL,
  event_time TIMESTAMP NOT NULL,
  event_type TEXT NOT NULL,
  severity TEXT NOT NULL
);

-- One row per employer assignment (candidate invite). stage is the furthest stage reached.
-- DISTKEY(organization_id), SORTKEY(invited_at)
CREATE TABLE candidate_funnel (
  id INT NOT NULL,
  organization_id INT NOT NULL,
  user_id INT NOT NULL,
  test_id INT NOT NULL,
  invited_at DATE NOT NULL,
  started_at TIMESTAMP NULL,
  completed_at TIMESTAMP NULL,
  score NUMERIC(5,1) NULL,
  stage TEXT NOT NULL,
  hired_at DATE NULL
);
