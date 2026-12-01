# Agent Engineering & Quantitative Research Guardrails

1. **Zero Look-Ahead Law**: Every eligibility mask, winsorization threshold, cross-sectional z-score, factor value, and portfolio weight at rebalance date `t` MUST depend strictly on data with timestamp `<= t`. Execution happens no earlier than `t+1` open. Never use `.bfill()`, full-sample scaling, or future index membership.
2. **No Silent Data Drops**: Never silently drop delisted tickers, missing exit prices, or anomalous returns. Log every anomaly in `outputs/audit/` and apply the explicit `delisting_haircut` policy.
3. **Price vs. Turnover Separation**: Use `adj_close` / `adj_open` for returns, momentum, reversal, and volatility. Use unadjusted INR traded value (`turnover_inr`) for Amihud illiquidity and turnover surprise.
4. **No Fundamentals in v1**: Do not add P/E, P/B, ROE, market cap from undated snapshots, or earnings features.
5. **No Data Commits**: Never stage or commit files under `references/`, `data/raw/`, or `data/processed/`.
6. **Honest Trial Accounting & No OOS Snooping**:
   - Every factor or backtest evaluation MUST append an entry to `outputs/trial_registry.jsonl`.
   - Never tune parameters, pick factors, or modify preprocessing after viewing OOS holdout metrics.
   - Never fabricate, round up, or embellish numbers in `RESEARCH_REPORT.md` or `README.md`. All report tables must be programmatically rendered from `outputs/tables/*.csv`.
7. **Milestone Gate Discipline**: Complete one milestone at a time. Run `pytest` and `ruff check .` after every milestone. Do not move to the next milestone until all gate tests pass.
8. **Indian Cash-Equity Honesty**: Always present `Q5` long-only as the primary investable strategy (benchmarked against both the index and EW-Universe) and explicitly label `Q5 - Q1` long-short as a non-tradable research diagnostic.
