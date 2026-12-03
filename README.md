# Recession-Indicators

Estimates the risk of a US recession within six months using only the economic data that was published at the time. Most recession models are tested on today's revised data, which knows things forecasters didn't; this one pulls each series as of every past forecast date from ALFRED, the St. Louis Fed's archive of data vintages, so a backtest sees the same numbers a forecaster did.

There is no committed backtest result yet. `backtest.py` runs a month-by-month walk-forward test from 1980, retraining at each step, and reports precision, recall, F1 and a confusion matrix against NBER recession dates, but its output hasn't been saved here.

## Inputs

Six series from FRED: the 10-year minus 2-year Treasury spread (`T10Y2Y`), unemployment (`UNRATE`), industrial production (`INDPRO`), nonfarm payrolls (`PAYEMS`), housing starts (`HOUST`) and the high-yield credit spread (`BAMLH0A0HYM2`). `features.py` turns them into yield-curve slope and curvature, the Sahm rule, deviations from trend and a credit-stress measure, differenced where needed to make them stationary.

## Model

Three sub-models produce a 0 to 100 risk score:

| Sub-model | Method | Output |
|---|---|---|
| Economist | Rules: an inverted curve and a triggered Sahm rule give 90; either one alone gives 50 | Risk score |
| Statistician | Logistic regression on the features, with balanced class weights, trained on NBER recession months (`USREC`) | Probability scaled to 0 to 100 |
| Regime filter | Two-regime Markov-switching model on year-over-year CPI inflation | Multiplier: 1.2 in the high-volatility regime, 1.0 otherwise |

The composite is the average of the first two, times the regime multiplier, capped at 100. A persistence filter can require the score to stay above 60 for two consecutive months before it counts as a signal, which trades lead time for fewer false alarms.

## Run it

```
pip install -r requirements.txt
export FRED_API_KEY=...          # free at https://fred.stlouisfed.org/docs/api/api_key.html
python examples/vintage_snapshot.py   # what the data looked like on 2008-09-15
python examples/backtest.py           # walk-forward backtest, with and without the persistence filter
```

## Limitations

The rule-based sub-model's thresholds and the 1.2 regime multiplier were set by judgment. When ALFRED has no vintage for a series on a given date, the loader falls back to current FRED data, which is revised and brings back some of the look-ahead the design exists to avoid; the loader records which series fell back. With six recessions since 1980, any precision or recall figure comes with wide uncertainty.

## How this was built

Parts of this code were written with AI coding assistants and reviewed by me.
