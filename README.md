# Edtech Solution DS Task 14 - Time Series Analysis

## Task

Perform time series analysis on the AirPassengers dataset.

## Objective

The objective is to understand temporal data by identifying trend, seasonality, stationarity, and future forecasts.

## What I Did

- Created the AirPassengers monthly dataset.
- Performed trend and seasonality decomposition.
- Generated a decomposition plot.
- Tested stationarity using an ADF-style regression test.
- Applied seasonal differencing.
- Forecasted the next 12 months using SARIMA if available, otherwise a SARIMA-style seasonal drift fallback.
- Generated a forecast plot.
- Created a detailed forecasting report.
- Added interview questions and answers.

## Dataset

File: `air_passengers.csv`

Columns:

- `month`
- `passengers`

The dataset contains monthly airline passenger counts from 1949 to 1960.

## Files Included

- `time_series_analysis.py` - complete analysis and forecasting code
- `air_passengers.csv` - dataset
- `decomposition_plot.svg` - trend, seasonality, residual plot
- `forecast_plot.svg` - historical and forecast plot
- `forecasting_report.txt` - detailed report
- `model_summary.json` - stationarity and forecast summary
- `interview_questions.md` - interview questions and answers
- `requirements.txt` - required libraries

## How to Run

```bash
python time_series_analysis.py
```

## Final Outcome

The AirPassengers dataset shows a strong upward trend and yearly seasonality. The stationarity check shows that the original series is non-stationary, and differencing improves stationarity. A SARIMA/SARIMA-style approach is suitable for forecasting because it handles both trend and seasonality.
