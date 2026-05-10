# trading_setup

Reusable intraday backtest template.

This folder is the stripped trading architecture you can copy whenever you want to test a new strategy. It keeps the reusable machinery and removes strategy-specific model code.

Preserved:

- Zerodha authentication and instrument loading
- Historical intraday data pull/cache refresh
- Missing-bar alignment checks
- Brokerage, statutory charges, slippage, and impact-cost logic
- Paper broker, live broker class, order queue, rate limiting, and risk checks
- Sequential test and walk-forward replay
- Day-end/manual square-off handling

Strategy hooks:

- `build_strategy_indicators`
- `apply_strategy_placeholders`
- `compute_trade_setup`
- `build_trade_decision`
- `run_live_paper_pipeline`

Current behavior:

- The template emits `HOLD` for every row.
- It should run the full backtest plumbing but produce no trades until a strategy writes `BUY`/`SELL` signals.

Typical copy flow for a new strategy:

```powershell
Copy-Item -Recurse ".\trading_setup" ".\strategy_my_new_backtest"
Rename-Item ".\strategy_my_new_backtest\trading_setup.py" "strategy_my_new_backtest.py"
```

Typical run command:

```powershell
python .\trading_setup.py --credentials .\kite_credentials.txt --refresh-existing-data
```
