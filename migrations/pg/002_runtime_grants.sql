GRANT USAGE ON SCHEMA private_paper TO :"runtime_role";
GRANT SELECT, INSERT ON private_paper.owners, private_paper.trades,
    private_paper.settings, private_paper.equity_marks TO :"runtime_role";
GRANT UPDATE ON private_paper.trades, private_paper.settings TO :"runtime_role";
