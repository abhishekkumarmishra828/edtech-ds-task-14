"""
Task 14: Time Series Analysis

Dataset: AirPassengers monthly passenger counts.

This script performs:
- trend and seasonality decomposition
- stationarity check using an ADF-style regression test
- SARIMA-style forecasting with a statsmodels fallback
- SVG plot generation without paid tools
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "air_passengers.csv"
DECOMPOSITION_PLOT_PATH = BASE_DIR / "decomposition_plot.svg"
FORECAST_PLOT_PATH = BASE_DIR / "forecast_plot.svg"
REPORT_PATH = BASE_DIR / "forecasting_report.txt"
SUMMARY_PATH = BASE_DIR / "model_summary.json"


AIR_PASSENGERS = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
    115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
    171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
    204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
    284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
    340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]


def create_air_passengers_dataset() -> pd.DataFrame:
    dates = pd.date_range("1949-01-01", periods=len(AIR_PASSENGERS), freq="MS")
    return pd.DataFrame({"month": dates, "passengers": AIR_PASSENGERS})


def moving_average(values: np.ndarray, window: int = 12) -> np.ndarray:
    trend = np.full(len(values), np.nan)
    half = window // 2
    for i in range(half, len(values) - half):
        trend[i] = values[i - half : i + half].mean()
    return trend


def additive_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    values = result["passengers"].to_numpy(dtype=float)
    result["trend"] = moving_average(values, 12)
    detrended = result["passengers"] - result["trend"]
    result["month_num"] = result["month"].dt.month
    seasonal_map = detrended.groupby(result["month_num"]).mean()
    seasonal_map = seasonal_map - seasonal_map.mean()
    result["seasonal"] = result["month_num"].map(seasonal_map)
    result["residual"] = result["passengers"] - result["trend"] - result["seasonal"]
    return result


def adf_style_test(series: pd.Series) -> dict[str, float | str]:
    """
    A compact ADF-style test:
    delta_y = alpha + gamma * y_lag + error

    If gamma is strongly negative, the series is more likely stationary.
    Critical values are simple reference values used for interpretation.
    """
    y = series.to_numpy(dtype=float)
    dy = np.diff(y)
    y_lag = y[:-1]
    x = np.column_stack([np.ones(len(y_lag)), y_lag])

    beta = np.linalg.lstsq(x, dy, rcond=None)[0]
    residuals = dy - x @ beta
    dof = len(dy) - x.shape[1]
    sigma2 = (residuals @ residuals) / dof
    covariance = sigma2 * np.linalg.inv(x.T @ x)
    gamma_se = math.sqrt(covariance[1, 1])
    t_stat = beta[1] / gamma_se

    conclusion = "Stationary" if t_stat < -3.45 else "Non-stationary"
    return {
        "adf_t_statistic": float(t_stat),
        "reference_1_percent": -3.45,
        "reference_5_percent": -2.87,
        "reference_10_percent": -2.57,
        "conclusion": conclusion,
    }


def seasonal_difference(series: pd.Series, period: int = 12) -> pd.Series:
    return series.diff(period).dropna()


def forecast_sarima_style(df: pd.DataFrame, periods: int = 12) -> pd.DataFrame:
    """
    Uses statsmodels SARIMAX if available. Otherwise uses seasonal drift:
    forecast[t+12] = last_same_month + average annual seasonal growth.
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = SARIMAX(
            df["passengers"],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False)
        pred = fitted.forecast(periods)
        method = "SARIMA(1,1,1)(1,1,1,12) using statsmodels"
    except Exception:
        values = df["passengers"].to_numpy(dtype=float)
        annual_changes = values[12:] - values[:-12]
        monthly_growth = []
        for month_index in range(12):
            month_changes = annual_changes[month_index::12]
            monthly_growth.append(float(np.mean(month_changes[-3:])))
        last_year = values[-12:]
        pred = np.array([last_year[i] + monthly_growth[i] for i in range(periods)])
        method = "SARIMA-style seasonal drift fallback"

    future_dates = pd.date_range(df["month"].iloc[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
    return pd.DataFrame({"month": future_dates, "forecast_passengers": np.round(pred, 2), "method": method})


def scale_points(values: np.ndarray, width: int, height: int, pad: int, y_min: float, y_max: float) -> list[tuple[float, float]]:
    points = []
    usable_w = width - 2 * pad
    usable_h = height - 2 * pad
    for i, value in enumerate(values):
        x = pad + (i / max(1, len(values) - 1)) * usable_w
        y = pad + (1 - ((value - y_min) / (y_max - y_min))) * usable_h
        points.append((x, y))
    return points


def polyline(points: list[tuple[float, float]], color: str) -> str:
    valid = [(x, y) for x, y in points if not (math.isnan(x) or math.isnan(y))]
    joined = " ".join(f"{x:.1f},{y:.1f}" for x, y in valid)
    return f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2.2" />'


def create_decomposition_svg(decomp: pd.DataFrame) -> str:
    width = 980
    panel_h = 180
    pad = 42
    panels = [
        ("Observed Passengers", decomp["passengers"].to_numpy(dtype=float), "#235789"),
        ("Trend", decomp["trend"].to_numpy(dtype=float), "#2f8f72"),
        ("Seasonality", decomp["seasonal"].to_numpy(dtype=float), "#b06d18"),
        ("Residual", decomp["residual"].to_numpy(dtype=float), "#b33f62"),
    ]
    height = panel_h * len(panels)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    svg.append('<rect width="100%" height="100%" fill="#fbfcfe"/>')

    for idx, (title, values, color) in enumerate(panels):
        y_offset = idx * panel_h
        valid = values[~np.isnan(values)]
        y_min = float(valid.min())
        y_max = float(valid.max())
        if y_min == y_max:
            y_max = y_min + 1
        shifted_points = [(x, y + y_offset) for x, y in scale_points(values, width, panel_h, pad, y_min, y_max)]
        svg.append(f'<text x="28" y="{y_offset + 26}" font-family="Arial" font-size="18" font-weight="700" fill="#17252f">{title}</text>')
        svg.append(f'<line x1="{pad}" y1="{y_offset + panel_h - pad}" x2="{width - pad}" y2="{y_offset + panel_h - pad}" stroke="#d7dee8"/>')
        svg.append(f'<line x1="{pad}" y1="{y_offset + pad}" x2="{pad}" y2="{y_offset + panel_h - pad}" stroke="#d7dee8"/>')
        svg.append(polyline(shifted_points, color))
    svg.append("</svg>")
    return "\n".join(svg)


def create_forecast_svg(df: pd.DataFrame, forecast: pd.DataFrame) -> str:
    width = 980
    height = 440
    pad = 54
    hist = df["passengers"].to_numpy(dtype=float)
    fut = forecast["forecast_passengers"].to_numpy(dtype=float)
    combined = np.concatenate([hist, fut])
    y_min, y_max = float(combined.min()) * 0.92, float(combined.max()) * 1.08
    all_points = scale_points(combined, width, height, pad, y_min, y_max)
    hist_points = all_points[: len(hist)]
    forecast_points = all_points[len(hist) - 1 :]

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    svg.append('<rect width="100%" height="100%" fill="#fbfcfe"/>')
    svg.append('<text x="28" y="32" font-family="Arial" font-size="22" font-weight="700" fill="#17252f">AirPassengers Forecast</text>')
    svg.append(f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#d7dee8"/>')
    svg.append(f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#d7dee8"/>')
    svg.append(polyline(hist_points, "#235789"))
    svg.append(polyline(forecast_points, "#d05a2a"))
    svg.append('<rect x="690" y="28" width="240" height="62" rx="8" fill="#ffffff" stroke="#d7dee8"/>')
    svg.append('<line x1="710" y1="50" x2="760" y2="50" stroke="#235789" stroke-width="3"/><text x="770" y="55" font-family="Arial" font-size="14">Historical</text>')
    svg.append('<line x1="710" y1="74" x2="760" y2="74" stroke="#d05a2a" stroke-width="3"/><text x="770" y="79" font-family="Arial" font-size="14">Forecast</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def build_report(df: pd.DataFrame, decomp: pd.DataFrame, forecast: pd.DataFrame, adf_raw: dict, adf_diff: dict) -> str:
    growth = ((df["passengers"].iloc[-1] - df["passengers"].iloc[0]) / df["passengers"].iloc[0]) * 100
    peak_month = df.loc[df["passengers"].idxmax(), "month"].strftime("%Y-%m")
    low_month = df.loc[df["passengers"].idxmin(), "month"].strftime("%Y-%m")
    method = forecast["method"].iloc[0]

    lines = [
        "Task 14: Time Series Analysis and Forecasting Report",
        "=" * 56,
        "",
        "Dataset:",
        "AirPassengers monthly airline passenger data from 1949 to 1960.",
        f"Total observations: {len(df)}",
        "",
        "Exploratory Findings:",
        f"Starting passengers: {int(df['passengers'].iloc[0])}",
        f"Ending passengers: {int(df['passengers'].iloc[-1])}",
        f"Total growth: {growth:.2f}%",
        f"Lowest month: {low_month}",
        f"Highest month: {peak_month}",
        "",
        "Decomposition:",
        "The series has a clear upward trend and repeating yearly seasonality.",
        "Passenger counts usually rise during mid-year travel months and fall near year end.",
        "",
        "ADF-Style Stationarity Test on Original Series:",
        json.dumps(adf_raw, indent=2),
        "",
        "ADF-Style Stationarity Test after Seasonal Differencing:",
        json.dumps(adf_diff, indent=2),
        "",
        "Forecasting Method:",
        method,
        "",
        "Next 12-Month Forecast:",
        forecast[["month", "forecast_passengers"]].to_string(index=False),
        "",
        "Final Outcome:",
        "The AirPassengers series is trend-driven and seasonal. After differencing, stationarity improves.",
        "A SARIMA/SARIMA-style approach is suitable because it handles both trend and yearly seasonality.",
    ]
    return "\n".join(lines)


def main() -> None:
    df = create_air_passengers_dataset()
    df.to_csv(DATASET_PATH, index=False)

    decomp = additive_decomposition(df)
    adf_raw = adf_style_test(df["passengers"])
    adf_diff = adf_style_test(seasonal_difference(df["passengers"]))
    forecast = forecast_sarima_style(df, periods=12)

    DECOMPOSITION_PLOT_PATH.write_text(create_decomposition_svg(decomp), encoding="utf-8")
    FORECAST_PLOT_PATH.write_text(create_forecast_svg(df, forecast), encoding="utf-8")
    REPORT_PATH.write_text(build_report(df, decomp, forecast, adf_raw, adf_diff), encoding="utf-8")

    summary = {
        "dataset_rows": len(df),
        "date_range": [df["month"].iloc[0].strftime("%Y-%m"), df["month"].iloc[-1].strftime("%Y-%m")],
        "forecast_periods": 12,
        "forecast_method": forecast["method"].iloc[0],
        "original_stationarity": adf_raw,
        "seasonal_difference_stationarity": adf_diff,
        "forecast_preview": forecast.to_dict(orient="records"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"Saved dataset: {DATASET_PATH}")
    print(f"Saved decomposition plot: {DECOMPOSITION_PLOT_PATH}")
    print(f"Saved forecast plot: {FORECAST_PLOT_PATH}")
    print(f"Saved report: {REPORT_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")
    print(f"Forecast method: {forecast['method'].iloc[0]}")


if __name__ == "__main__":
    main()
