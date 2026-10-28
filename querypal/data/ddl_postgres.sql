-- EduTest commerce and support (PostgreSQL 16).
-- organization_id and test_id are shared keys with MySQL: no cross-engine foreign key is possible.
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS contracts;
DROP TABLE IF EXISTS plans;
DROP TABLE IF EXISTS support_tickets;
DROP TABLE IF EXISTS crm_accounts;
DROP TABLE IF EXISTS content_licenses;

CREATE TABLE plans (
  id INT PRIMARY KEY,
  name TEXT NOT NULL,
  segment TEXT NOT NULL,
  price_per_seat NUMERIC(8,2) NOT NULL
);

CREATE TABLE contracts (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  plan_id INT NOT NULL REFERENCES plans(id),
  start_date DATE NOT NULL,
  end_date DATE NOT NULL,
  term_months INT NOT NULL,
  seats INT NOT NULL,
  mrr NUMERIC(10,2) NOT NULL,
  status TEXT NOT NULL,
  cancelled_at DATE NULL
);

CREATE TABLE invoices (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  contract_id INT NOT NULL REFERENCES contracts(id),
  invoice_date DATE NOT NULL,
  due_date DATE NOT NULL,
  amount NUMERIC(10,2) NOT NULL,
  currency CHAR(3) NOT NULL,
  status TEXT NOT NULL
);

CREATE TABLE payments (
  id INT PRIMARY KEY,
  invoice_id INT NOT NULL REFERENCES invoices(id),
  organization_id INT NOT NULL,
  paid_at DATE NOT NULL,
  amount NUMERIC(10,2) NOT NULL,
  method TEXT NOT NULL,
  kind TEXT NOT NULL
);

CREATE TABLE support_tickets (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  user_id INT NULL,
  created_at TIMESTAMP NOT NULL,
  resolved_at TIMESTAMP NULL,
  category TEXT NOT NULL,
  priority TEXT NOT NULL,
  channel TEXT NOT NULL,
  status TEXT NOT NULL,
  first_response_minutes INT NOT NULL,
  csat INT NULL
);

CREATE TABLE crm_accounts (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL UNIQUE,
  account_name TEXT NOT NULL,
  segment TEXT NOT NULL,
  region TEXT NOT NULL,
  industry TEXT NOT NULL,
  csm_id INT NOT NULL,
  csm_name TEXT NOT NULL,
  lifecycle_stage TEXT NOT NULL,
  health_score INT NOT NULL,
  arr NUMERIC(12,2) NOT NULL,
  renewal_date DATE NULL,
  last_contact_date DATE NOT NULL
);

CREATE TABLE content_licenses (
  id INT PRIMARY KEY,
  organization_id INT NOT NULL,
  test_id INT NOT NULL,
  license_type TEXT NOT NULL,
  start_date DATE NOT NULL,
  end_date DATE NULL,
  fee_usd NUMERIC(10,2) NOT NULL,
  status TEXT NOT NULL
);

CREATE INDEX ON invoices (organization_id, invoice_date);
CREATE INDEX ON payments (invoice_id);
CREATE INDEX ON support_tickets (organization_id, created_at);
CREATE INDEX ON content_licenses (organization_id);
