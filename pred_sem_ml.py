import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter("ignore", ConvergenceWarning)

try:
    from statsmodels.tsa.forecasting.theta import ThetaModel
    HAS_THETA = True
except Exception:
    HAS_THETA = False


# =========================
# CONFIG
# =========================
TICKER = "AAPL"
YEAR = 2026
N_FORECAST = 5
SPLIT_RATIO = 0.7

ARIMA_P = [0, 1, 2]
ARIMA_D = [0, 1]
ARIMA_Q = [0, 1, 2]

ETS_TREND = [None, "add"]
ETS_DAMPED = [False, True]
ETS_SEASONAL = [None]


# =========================
# UTIL
# =========================
def pick_price_field(df: pd.DataFrame) -> str:
    if not isinstance(df.columns, pd.MultiIndex):
        if "Adj Close" in df.columns:
            return "Adj Close"
        if "Close" in df.columns:
            return "Close"
        return df.columns[0]

    levels = [set(df.columns.get_level_values(i)) for i in range(df.columns.nlevels)]
    if any("Adj Close" in lv for lv in levels):
        return "Adj Close"
    if any("Close" in lv for lv in levels):
        return "Close"
    return list(levels[-1])[0]


def get_price_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    target = pick_price_field(df)

    if isinstance(df.columns, pd.MultiIndex):
        sub = None
        for lvl in range(df.columns.nlevels):
            try:
                sub = df.xs(target, level=lvl, axis=1)
                break
            except Exception:
                pass

        if sub is None:
            return pd.Series(df.iloc[:, 0]).dropna().squeeze()

        if isinstance(sub, pd.DataFrame):
            if sub.shape[1] == 1:
                return sub.iloc[:, 0].dropna().squeeze()
            if ticker in sub.columns:
                return sub[ticker].dropna().squeeze()
            return sub.iloc[:, 0].dropna().squeeze()

        return pd.Series(sub).dropna().squeeze()

    s = df[target] if target in df.columns else df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.Series(s).dropna().squeeze()


def split_train_val(jan: pd.Series, ratio: float):
    cut = int(len(jan) * ratio)
    return jan.iloc[:cut], jan.iloc[cut:]


def calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_t = np.asarray(y_true).reshape(-1)
    y_p = np.asarray(y_pred).reshape(-1)

    mae = mean_absolute_error(y_t, y_p)
    mse = mean_squared_error(y_t, y_p)
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100)

    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}


def format_date_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


# =========================
# 1) DADOS
# =========================
start = f"{YEAR}-01-01"
end = f"{YEAR}-02-15"

df = yf.download(TICKER, start=start, end=end, progress=False)
if df.empty:
    raise ValueError("Sem dados. Verifique ticker/intervalo.")

col_used = pick_price_field(df)
s = get_price_series(df, TICKER).copy().squeeze()

jan = s[s.index.month == 1].copy().asfreq("B").ffill()
feb_all = s[s.index.month == 2].copy()
feb = feb_all.iloc[:N_FORECAST].copy()

if len(jan) < 12:
    raise ValueError("Janeiro com poucos dados. Ajuste YEAR ou ticker.")
if len(feb) < 3:
    raise ValueError("Poucos pregões de fevereiro no intervalo. Aumente 'end'.")

train_jan, val_jan = split_train_val(jan, SPLIT_RATIO)

print(f"\nTicker: {TICKER} | Ano base: {YEAR}")
print(f"Coluna usada: {col_used}")
print(f"Janeiro: {len(jan)} pontos | Validação interna: {len(val_jan)} pontos | Previsão Fev: {len(feb)} pontos")


# =========================
# 2) MÉTODOS (salvar previsões)
# =========================
preds = {}
params = {}

# Naive
preds["Naive"] = pd.Series(np.repeat(jan.iloc[-1], len(feb)), index=feb.index)
params["Naive"] = {}

# Drift
y0, yT = float(jan.iloc[0]), float(jan.iloc[-1])
T = len(jan) - 1
slope = 0.0 if T <= 0 else (yT - y0) / T
preds["Drift"] = pd.Series([yT + slope * h for h in range(1, len(feb) + 1)], index=feb.index)
params["Drift"] = {}

# SES (alpha via validação)
best = {"alpha": None, "mae": np.inf}
for alpha in np.linspace(0.05, 0.95, 19):
    try:
        fit = SimpleExpSmoothing(train_jan).fit(smoothing_level=float(alpha), optimized=False)
        pred_val = np.asarray(fit.forecast(len(val_jan))).reshape(-1)
        mae = mean_absolute_error(val_jan.values, pred_val)
        if mae < best["mae"]:
            best = {"alpha": float(alpha), "mae": float(mae)}
    except Exception:
        continue

ses_fit = SimpleExpSmoothing(jan).fit(smoothing_level=best["alpha"], optimized=False)
preds["SES"] = pd.Series(np.asarray(ses_fit.forecast(len(feb))).reshape(-1), index=feb.index)
params["SES"] = {"alpha": best["alpha"]}

# ETS (trend/damped via validação)
best_mae = np.inf
best_cfg = None
for trend in ETS_TREND:
    for damped in ETS_DAMPED:
        for seasonal in ETS_SEASONAL:
            try:
                fit = ExponentialSmoothing(
                    train_jan, trend=trend, damped_trend=damped, seasonal=seasonal
                ).fit(optimized=True)

                pred_val = np.asarray(fit.forecast(len(val_jan))).reshape(-1)
                mae = mean_absolute_error(val_jan.values, pred_val)
                if mae < best_mae:
                    best_mae = mae
                    best_cfg = {"trend": trend, "damped_trend": damped, "seasonal": seasonal}
            except Exception:
                continue

ets_fit = ExponentialSmoothing(
    jan, trend=best_cfg["trend"], damped_trend=best_cfg["damped_trend"], seasonal=best_cfg["seasonal"]
).fit(optimized=True)

preds["ETS"] = pd.Series(np.asarray(ets_fit.forecast(len(feb))).reshape(-1), index=feb.index)
params["ETS"] = best_cfg

# ARIMA (p,d,q via validação) - mais estável: trend="n" ou "c". Aqui mantemos "c".
best_mae = np.inf
best_order = None

for p in ARIMA_P:
    for d in ARIMA_D:
        for q in ARIMA_Q:
            try:
                model = SARIMAX(
                    train_jan,
                    order=(p, d, q),
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                fit = model.fit(disp=False)
                pred_val = np.asarray(fit.forecast(len(val_jan))).reshape(-1)
                mae = mean_absolute_error(val_jan.values, pred_val)
                if mae < best_mae:
                    best_mae = mae
                    best_order = (p, d, q)
            except Exception:
                continue

if best_order is not None:
    arima_fit = SARIMAX(
        jan,
        order=best_order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)

    preds["ARIMA"] = pd.Series(np.asarray(arima_fit.forecast(len(feb))).reshape(-1), index=feb.index)
    params["ARIMA"] = {"order(p,d,q)": best_order}
else:
    # se tudo falhar, não inclui
    pass

# Theta
if HAS_THETA:
    best = {"deseasonalize": None, "mae": np.inf}
    for deseasonalize in [True, False]:
        try:
            tm = ThetaModel(train_jan, deseasonalize=deseasonalize)
            fit = tm.fit()
            pred_val = np.asarray(fit.forecast(len(val_jan))).reshape(-1)
            mae = mean_absolute_error(val_jan.values, pred_val)
            if mae < best["mae"]:
                best = {"deseasonalize": deseasonalize, "mae": float(mae)}
        except Exception:
            continue

    tm_full = ThetaModel(jan, deseasonalize=best["deseasonalize"])
    fit_full = tm_full.fit()
    preds["Theta"] = pd.Series(np.asarray(fit_full.forecast(len(feb))).reshape(-1), index=feb.index)
    params["Theta"] = {"deseasonalize": best["deseasonalize"]}

# =========================
# 3) TABELAS
# =========================
scores = {name: calc_metrics(feb, pred) for name, pred in preds.items()}
summary = pd.DataFrame(scores).T.sort_values("MAPE(%)")

detail = pd.DataFrame({"Real": feb})
for name, pred in preds.items():
    detail[name] = pred.values

print("\n===== RESUMO (ordenado por menor MAPE) =====")
print(summary)

print("\n===== DETALHADO (Real vs Previsões) =====")
print(detail)

# =========================
# 4) GRÁFICOS (CONCERTADOS)
# =========================

# (A) Visão geral: Janeiro + Real Fev (sem encher com previsões)
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(jan.index, jan.values, label="Janeiro (treino)")
ax.plot(feb.index, feb.values, label="Real (Fev - 1ª semana)")
ax.set_title(f"{TICKER} - Série (Janeiro) e Real (1ª semana de Fevereiro)")
ax.legend(loc="best")
format_date_axis(ax)
fig.tight_layout()
plt.show()

# (B) Zoom: só 1ª semana de Fevereiro (Real + previsões)
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(feb.index, feb.values, marker="o", label="Real (Fev)")

for name, pred in preds.items():
    ax.plot(pred.index, pred.values, marker="o", label=f"Prev {name}")

ax.set_title(f"{TICKER} - Zoom: previsões na 1ª semana de Fevereiro (sem ML)")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)  # legenda fora
format_date_axis(ax)
fig.tight_layout()
plt.show()

# (C) Erro diário (Prev - Real)
fig, ax = plt.subplots(figsize=(11, 5))
for name, pred in preds.items():
    err = pred.values - feb.values
    ax.plot(feb.index, err, marker="o", label=name)

ax.axhline(0)
ax.set_title(f"{TICKER} - Erro diário (Previsto - Real) | 1ª semana de Fevereiro")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
format_date_axis(ax)
fig.tight_layout()
plt.show()

# (D) Barras de MAPE
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(summary.index, summary["MAPE(%)"].values)
ax.set_title(f"{TICKER} - Comparação por MAPE(%) (menor é melhor)")
plt.xticks(rotation=30, ha="right")
fig.tight_layout()
plt.show()
