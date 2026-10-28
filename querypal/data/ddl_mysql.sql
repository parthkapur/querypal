-- EduTest OLTP core (MySQL 8).
-- Foreign keys are declared. load.py turns the checks off during bulk load (users and classes point at each other).
DROP TABLE IF EXISTS responses;
DROP TABLE IF EXISTS attempts;
DROP TABLE IF EXISTS test_assignments;
DROP TABLE IF EXISTS test_questions;
DROP TABLE IF EXISTS questions;
DROP TABLE IF EXISTS tests;
DROP TABLE IF EXISTS classes;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS organizations;

CREATE TABLE organizations (
  id INT PRIMARY KEY,
  name VARCHAR(120) NOT NULL,
  type VARCHAR(12) NOT NULL CHECK (type IN ('school','university','employer')),
  region VARCHAR(8) NOT NULL,
  country CHAR(2) NOT NULL,
  created_at DATE NOT NULL,
  is_active TINYINT(1) NOT NULL
);

CREATE TABLE users (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  class_id INT NULL,
  role VARCHAR(12) NOT NULL,
  name VARCHAR(120) NOT NULL,
  email VARCHAR(120) NOT NULL,
  created_at DATE NOT NULL,
  FOREIGN KEY (organization_id) REFERENCES organizations(id)
);

CREATE TABLE classes (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  name VARCHAR(60) NOT NULL,
  teacher_id INT NOT NULL,
  grade_level INT NULL,
  created_at DATE NOT NULL,
  FOREIGN KEY (organization_id) REFERENCES organizations(id),
  FOREIGN KEY (teacher_id) REFERENCES users(id)
);

ALTER TABLE users ADD FOREIGN KEY (class_id) REFERENCES classes(id);

CREATE TABLE tests (
  id INT PRIMARY KEY,
  organization_id INT NULL,
  title VARCHAR(120) NOT NULL,
  subject VARCHAR(40) NOT NULL,
  created_by INT NULL,
  duration_min INT NOT NULL,
  pass_mark INT NOT NULL,
  is_library TINYINT(1) NOT NULL,
  status VARCHAR(12) NOT NULL,
  created_at DATE NOT NULL,
  FOREIGN KEY (organization_id) REFERENCES organizations(id),
  FOREIGN KEY (created_by) REFERENCES users(id)
);

CREATE TABLE questions (
  id INT PRIMARY KEY,
  subject VARCHAR(40) NOT NULL,
  question_type VARCHAR(12) NOT NULL,
  difficulty DECIMAL(6,3) NOT NULL,
  discrimination DECIMAL(6,3) NOT NULL,
  created_at DATE NOT NULL
);

CREATE TABLE test_questions (
  test_id INT NOT NULL,
  question_id INT NOT NULL,
  position INT NOT NULL,
  points INT NOT NULL,
  PRIMARY KEY (test_id, question_id),
  FOREIGN KEY (test_id) REFERENCES tests(id),
  FOREIGN KEY (question_id) REFERENCES questions(id)
);

CREATE TABLE test_assignments (
  id INT PRIMARY KEY,
  test_id INT NOT NULL,
  organization_id INT NOT NULL,
  user_id INT NOT NULL,
  class_id INT NULL,
  assigned_date DATE NOT NULL,
  due_date DATE NOT NULL,
  status VARCHAR(12) NOT NULL,
  FOREIGN KEY (test_id) REFERENCES tests(id),
  FOREIGN KEY (organization_id) REFERENCES organizations(id),
  FOREIGN KEY (user_id) REFERENCES users(id),
  FOREIGN KEY (class_id) REFERENCES classes(id)
);

CREATE TABLE attempts (
  id INT PRIMARY KEY,
  assignment_id INT NOT NULL,
  user_id INT NOT NULL,
  test_id INT NOT NULL,
  organization_id INT NOT NULL,
  attempt_no INT NOT NULL,
  status VARCHAR(12) NOT NULL,
  started_at DATETIME NOT NULL,
  completed_at DATETIME NULL,
  duration_sec INT NULL,
  score DECIMAL(5,1) NULL,
  passed TINYINT(1) NULL,
  proctored TINYINT(1) NOT NULL,
  INDEX (started_at),
  FOREIGN KEY (assignment_id) REFERENCES test_assignments(id),
  FOREIGN KEY (user_id) REFERENCES users(id),
  FOREIGN KEY (test_id) REFERENCES tests(id),
  FOREIGN KEY (organization_id) REFERENCES organizations(id)
);

CREATE TABLE responses (
  id BIGINT PRIMARY KEY,
  attempt_id INT NOT NULL,
  question_id INT NOT NULL,
  is_correct TINYINT(1) NOT NULL,
  time_spent_sec INT NOT NULL,
  FOREIGN KEY (attempt_id) REFERENCES attempts(id),
  FOREIGN KEY (question_id) REFERENCES questions(id)
);
