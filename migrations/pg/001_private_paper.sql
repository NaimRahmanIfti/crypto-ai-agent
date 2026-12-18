-- Install once as a separate schema owner, in one transaction.
CREATE SCHEMA private_paper;
REVOKE ALL ON SCHEMA private_paper FROM PUBLIC;

CREATE TABLE private_paper.owners (
    owner_key text PRIMARY KEY CHECK (owner_key ~ '^[0-9a-f]{32}$'),
    user_id bigint NOT NULL UNIQUE
);
CREATE TABLE private_paper.trades (
    owner_key text REFERENCES private_paper.owners,
    id text NOT NULL,
    payload jsonb NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    PRIMARY KEY (owner_key, id)
);
CREATE TABLE private_paper.settings (
    owner_key text REFERENCES private_paper.owners,
    key text NOT NULL,
    value text,
    PRIMARY KEY (owner_key, key)
);
CREATE TABLE private_paper.equity_marks (
    owner_key text REFERENCES private_paper.owners,
    t bigint NOT NULL,
    payload text NOT NULL,
    PRIMARY KEY (owner_key, t)
);

DO $$
DECLARE
    tab text;
BEGIN
    FOREACH tab IN ARRAY ARRAY['owners','trades','settings','equity_marks'] LOOP
        EXECUTE format('ALTER TABLE private_paper.%I ENABLE ROW LEVEL SECURITY', tab);
        EXECUTE format('ALTER TABLE private_paper.%I FORCE ROW LEVEL SECURITY', tab);
        EXECUTE format($policy$
            CREATE POLICY workspace_only ON private_paper.%I
            USING (owner_key = current_setting('private_paper.owner_key', true))
            WITH CHECK (owner_key = current_setting('private_paper.owner_key', true))
        $policy$, tab);
    END LOOP;
END $$;
