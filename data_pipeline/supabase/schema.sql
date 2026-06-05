-- FinMind Supabase Schema
-- Run this once in your Supabase project: Dashboard → SQL Editor → New Query → paste & run

-- ─────────────────────────────────────────────
-- 1. Raw transactions (written by P1 pipeline)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id    TEXT        PRIMARY KEY,
    user_id           TEXT        NOT NULL,
    transaction_date  TIMESTAMPTZ NOT NULL,
    amount            NUMERIC(12, 2) NOT NULL,
    currency          TEXT        NOT NULL DEFAULT 'USD',
    merchant          TEXT,
    category          TEXT,
    payment_mode      TEXT,
    transaction_type  TEXT        NOT NULL CHECK (transaction_type IN ('debit', 'credit')),
    description       TEXT,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_transactions_user_id   ON transactions (user_id);
CREATE INDEX IF NOT EXISTS idx_transactions_date       ON transactions (transaction_date);
CREATE INDEX IF NOT EXISTS idx_transactions_category   ON transactions (category);


-- ─────────────────────────────────────────────
-- 2. User features (written by P1 after feature engineering)
--    Read by P2 agents via fetch_user_spending()
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS user_features (
    user_id              TEXT        PRIMARY KEY,
    monthly_avg_spend    NUMERIC(12, 2),
    last_month_spend     NUMERIC(12, 2),
    savings_rate         NUMERIC(5, 4),   -- e.g. 0.1800
    total_transactions   INTEGER,
    date_from            DATE,
    date_to              DATE,
    -- Top 3 categories by spend
    top_category_1       TEXT,
    top_category_2       TEXT,
    top_category_3       TEXT,
    -- Spend per category (USD)
    spend_groceries      NUMERIC(12, 2) DEFAULT 0,
    spend_food_dining    NUMERIC(12, 2) DEFAULT 0,
    spend_transport      NUMERIC(12, 2) DEFAULT 0,
    spend_subscriptions  NUMERIC(12, 2) DEFAULT 0,
    spend_shopping       NUMERIC(12, 2) DEFAULT 0,
    spend_bills          NUMERIC(12, 2) DEFAULT 0,
    spend_health         NUMERIC(12, 2) DEFAULT 0,
    spend_travel         NUMERIC(12, 2) DEFAULT 0,
    spend_entertainment  NUMERIC(12, 2) DEFAULT 0,
    spend_other          NUMERIC(12, 2) DEFAULT 0,
    updated_at           TIMESTAMPTZ DEFAULT NOW()
);


-- ─────────────────────────────────────────────
-- 3. Row-level security (enable after testing)
--    Uncomment when you add auth to the API
-- ─────────────────────────────────────────────
-- ALTER TABLE transactions  ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE user_features ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY "users see own data" ON transactions
--     FOR SELECT USING (auth.uid()::text = user_id);
-- CREATE POLICY "users see own features" ON user_features
--     FOR SELECT USING (auth.uid()::text = user_id);