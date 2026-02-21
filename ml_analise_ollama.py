# ============================================================
# FOCO TOTAL: ACC@5% (acertividade dentro de 5%)
# - Console, tabelas e gráficos priorizam:
#   * ACC@5% (por ticker e global)
#   * hits / misses
#   * quantidade fora de 5% (misses)
# - Mostra ranking Top 5 e Piores 5
#
# TREINO: 2025-01-01 -> 2026-01-31
# TESTE : 1ª semana Fev/2026 (5 pregões)
#
# + AGENTE IA (OLLAMA LOCAL) - MELHORADO:
#   Heurísticas melhores (sem afirmar causalidade):
#   - Lookback 2 dias (D-1/D-2): notícias podem impactar no dia seguinte
#   - "Retorno anormal" (z-score) do ativo no teste
#   - "Destoou do mercado": retorno do ativo - retorno do IBOV (alpha simples)
#   - "Relevância por palavras-chave": headlines com termos de evento (earnings, guidance, etc.)
#   - "Pressão de notícias": news_count elevado + sentimento forte + keywords
#   -> Gera Excel extra: br_top50_ai_explicacoes.xlsx
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import os
import contextlib
import io
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import pandas as pd
import numpy as np
import yfinance as yf

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import requests


# =========================
# CONFIG
# =========================
YEAR = 2026
N_FORECAST = 5

ACC_TOL_PCT = 5.0

TOP50_BR = [
    "ABEV3.SA","BBAS3.SA","BBDC3.SA","BBDC4.SA","BBSE3.SA",
    "B3SA3.SA","BPAC11.SA","BRAP4.SA","BRFS3.SA","BRKM5.SA",
    "CCRO3.SA","CIEL3.SA","CMIG4.SA","CPLE6.SA","CSAN3.SA",
    "CSNA3.SA","CVCB3.SA","CYRE3.SA","EGIE3.SA","ELET3.SA",
    "ELET6.SA","EMBR3.SA","ENBR3.SA","ENGI11.SA","EQTL3.SA",
    "GGBR4.SA","GOAU4.SA","HAPV3.SA","HYPE3.SA","IRBR3.SA",
    "ITSA4.SA","ITUB4.SA","JBSS3.SA","KLBN11.SA","LREN3.SA",
    "MGLU3.SA","MRFG3.SA","MRVE3.SA","MULT3.SA","NTCO3.SA",
    "PETR3.SA","PETR4.SA","PRIO3.SA","RADL3.SA","RAIL3.SA",
    "RENT3.SA","SUZB3.SA","TAEE11.SA","VALE3.SA","WEGE3.SA"
]

CTX_TICKERS = {
    "ibov": "^BVSP",
    "usdb": "USDBRL=X",
    "vix": "^VIX",
}

FREEZE_NEWS_FEATURES = "last"  # "zero" ou "last"

RET_LAGS_PREF = 8
PRICE_LAGS_PREF = 5
VOL_WINDOW_PREF = 5

XGB_PARAMS = dict(
    n_estimators=1200,
    max_depth=3,
    learning_rate=0.02,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.05,
    reg_lambda=3.0,
    random_state=42,
)

# =========================
# OLLAMA (LOCAL) - CONFIG
# =========================
# Ajuste via variáveis de ambiente:
#   OLLAMA_ENABLED=1
#   OLLAMA_URL=http://localhost:11434
#   OLLAMA_MODEL=llama3.1
#   OLLAMA_TIMEOUT=60
#
OLLAMA_ENABLED = os.getenv("OLLAMA_ENABLED", "1").strip() == "1"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "60").strip())

# =========================
# HEURÍSTICAS - CONFIG
# =========================
LOOKBACK_DAYS = 2               # considera D-1 e D-2
SENT_ABS_THR = 0.35             # Vader compound forte
NEWS_COUNT_PCTL = 75            # pico por percentil
ABRET_Z_THR = 1.25              # retorno anormal (z-score)
ALPHA_Z_THR = 1.10              # destoou do IBOV (z-score do alpha simples)
KEYWORD_SCORE_THR = 1           # >=1 keyword relevante no dia/lookup
HEADLINES_MAX_PER_DAY = 6       # limite de headlines no Excel
AGENT_MAX_HEADLINES_PROMPT = 14 # limite no prompt pro Ollama


# =========================
# HELPERS
# =========================
def to_series(x, name=None) -> pd.Series:
    if isinstance(x, pd.Series):
        s = x.copy()
    elif isinstance(x, pd.DataFrame):
        s = x.iloc[:, 0].copy()
    else:
        s = pd.Series(x)

    s = pd.to_numeric(s, errors="coerce").astype(float)
    if name:
        s.name = name
    return s.dropna().squeeze()

def auto_k(n_train: int, pref: int, min_left: int = 8) -> int:
    return int(min(pref, max(3, n_train - min_left)))

def safe_download_close(ticker: str, start: str, end: str) -> tuple[pd.Series, str]:
    def _dl(tk: str):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return yf.download(tk, start=start, end=end, progress=False, auto_adjust=True)

    try:
        df = _dl(ticker)
        if df is not None and not df.empty:
            if "Close" in df.columns:
                return to_series(df["Close"], ticker), "ok"
            return to_series(df.iloc[:, 0], ticker), "ok"
    except Exception:
        pass

    # fallback alternativo
    if ticker.endswith(".SA"):
        alt = ticker[:-3] + ".SAO"
        try:
            df = _dl(alt)
            if df is not None and not df.empty:
                if "Close" in df.columns:
                    return to_series(df["Close"], alt), f"ok_alt:{alt}"
                return to_series(df.iloc[:, 0], alt), f"ok_alt:{alt}"
        except Exception:
            pass

    return pd.Series(dtype=float), "falha_download"

def savefig(path: str, dpi: int = 180):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")

def _ape_pct(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_t = np.asarray(y_true, dtype=float).reshape(-1)
    y_p = np.asarray(y_pred, dtype=float).reshape(-1)
    denom = np.where(np.abs(y_t) < 1e-12, np.nan, y_t)
    return np.abs((y_t - y_p) / denom) * 100.0

def acc_at_pct(y_true: pd.Series, y_pred: pd.Series, tol_pct: float = 5.0) -> tuple[float, int, int, int]:
    ape = _ape_pct(y_true.values, y_pred.values)
    mask = ~np.isnan(ape)
    hits = int(np.sum((ape <= tol_pct) & mask))
    total = int(np.sum(mask))
    misses = int(total - hits)
    acc = float(hits / total * 100.0) if total > 0 else np.nan
    return acc, hits, misses, total

def calc_aux_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_t = np.asarray(y_true).reshape(-1)
    y_p = np.asarray(y_pred).reshape(-1)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    denom = np.where(np.abs(y_t) < 1e-12, np.nan, y_t)
    mape = float(np.nanmean(np.abs((y_t - y_p) / denom)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}

def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    mu = float(np.nanmean(s.values)) if len(s) else np.nan
    sd = float(np.nanstd(s.values)) if len(s) else np.nan
    if not np.isfinite(sd) or sd < 1e-12:
        return s * np.nan
    return (s - mu) / sd


# =========================
# NOTÍCIAS (Yahoo RSS + VADER)
# =========================
def fetch_yahoo_rss_headlines_rich(ticker: str) -> pd.DataFrame:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    feed = feedparser.parse(url)

    rows = []
    for e in feed.entries:
        if "published_parsed" in e and e.published_parsed is not None:
            dt = pd.Timestamp(*e.published_parsed[:6]).tz_localize(None)
        elif "updated_parsed" in e and e.updated_parsed is not None:
            dt = pd.Timestamp(*e.updated_parsed[:6]).tz_localize(None)
        else:
            continue

        title = (getattr(e, "title", "") or "").strip()
        summary = (getattr(e, "summary", "") or "").strip()
        link = (getattr(e, "link", "") or "").strip()
        text = f"{title}. {summary}".strip()

        rows.append({
            "date": dt.normalize(),
            "title": title,
            "summary": summary,
            "text": text,
            "link": link,
        })

    if not rows:
        return pd.DataFrame(columns=["date", "title", "summary", "text", "link"])
    return pd.DataFrame(rows)

def build_daily_news_features(ticker: str, start: str, end: str) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()
    news = fetch_yahoo_rss_headlines_rich(ticker)

    idx = pd.date_range(pd.to_datetime(start), pd.to_datetime(end), freq="B")
    if news.empty:
        return pd.DataFrame({"news_count": 0.0, "news_sent": 0.0}, index=idx)

    news = news[(news["date"] >= pd.to_datetime(start)) & (news["date"] <= pd.to_datetime(end))].copy()
    if news.empty:
        return pd.DataFrame({"news_count": 0.0, "news_sent": 0.0}, index=idx)

    news["sent"] = news["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])

    daily = news.groupby("date").agg(
        news_count=("text", "count"),
        news_sent=("sent", "mean"),
    )
    daily = daily.reindex(idx).fillna({"news_count": 0.0, "news_sent": 0.0})
    daily["news_count"] = daily["news_count"].astype(float)
    daily["news_sent"] = daily["news_sent"].astype(float)
    return daily

def build_daily_news_features_with_headlines(
    ticker: str,
    start: str,
    end: str,
    max_per_day: int = 6
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Retorna:
    - daily_features: index=BusinessDays, cols news_count/news_sent/kw_score
    - headlines: dataframe com date/title/link/sent/kw_hits (para Excel/prompt)
    """
    analyzer = SentimentIntensityAnalyzer()
    news = fetch_yahoo_rss_headlines_rich(ticker)
    idx = pd.date_range(pd.to_datetime(start), pd.to_datetime(end), freq="B")

    if news.empty:
        daily = pd.DataFrame({"news_count": 0.0, "news_sent": 0.0, "kw_score": 0.0}, index=idx)
        return daily, news

    news = news[(news["date"] >= pd.to_datetime(start)) & (news["date"] <= pd.to_datetime(end))].copy()
    if news.empty:
        daily = pd.DataFrame({"news_count": 0.0, "news_sent": 0.0, "kw_score": 0.0}, index=idx)
        return daily, news

    news["sent"] = news["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])

    # --- keywords (relevância por termos)
    KW = [
        # resultados / eventos corporativos
        "earnings","results","guidance","outlook","forecast",
        "dividend","buyback","repurchase","split",
        "downgrade","upgrade","rating","target price","price target",
        "lawsuit","investigation","sec","probe",
        "merger","acquisition","m&a","deal","sale",
        "default","restructuring","bankruptcy",
        # macro / brasil
        "selic","copom","inflation","cpi","interest rate","rates",
        "oil","brent","petrobras","iron ore","china",
        "currency","real","brl","dollar","usd",
    ]
    def kw_hits(text: str) -> int:
        t = (text or "").lower()
        hits = 0
        for k in KW:
            if k in t:
                hits += 1
        return hits

    news["kw_hits"] = news["text"].apply(kw_hits).astype(int)

    daily = news.groupby("date").agg(
        news_count=("text","count"),
        news_sent=("sent","mean"),
        kw_score=("kw_hits","sum"),
    )
    daily = daily.reindex(idx).fillna({"news_count": 0.0, "news_sent": 0.0, "kw_score": 0.0})
    daily["news_count"] = daily["news_count"].astype(float)
    daily["news_sent"] = daily["news_sent"].astype(float)
    daily["kw_score"] = daily["kw_score"].astype(float)

    # limita headlines por dia (as mais “carregadas”: kw_hits e |sent|)
    news2 = news.copy()
    news2["abs_sent"] = np.abs(news2["sent"].astype(float))
    news2 = news2.sort_values(["date","kw_hits","abs_sent"], ascending=[True, False, False])
    news2 = news2.groupby("date").head(max_per_day).reset_index(drop=True)

    return daily, news2[["date","title","link","sent","kw_hits","text"]].copy()


# =========================
# FEATURES (alvo = retorno log)
# =========================
def make_features(price: pd.Series, ibov: pd.Series, usdb: pd.Series, vix: pd.Series,
                  news_feat: pd.DataFrame, n_ret_lags: int, n_price_lags: int, vol_window: int) -> pd.DataFrame:

    price = to_series(price, "price")
    ibov = to_series(ibov, "ibov").reindex(price.index).ffill()
    usdb = to_series(usdb, "usdb").reindex(price.index).ffill()
    vix  = to_series(vix, "vix").reindex(price.index).ffill()

    news = news_feat.reindex(price.index).fillna({"news_count": 0.0, "news_sent": 0.0})

    logp = np.log(price)
    ret = logp.diff()

    df = pd.DataFrame(index=price.index)
    df["y"] = ret

    for k in range(1, n_ret_lags + 1):
        df[f"ret_lag_{k}"] = ret.shift(k)

    for k in range(1, n_price_lags + 1):
        df[f"price_lag_{k}"] = price.shift(k)

    df[f"vol_{vol_window}"] = ret.rolling(vol_window).std()

    df["ibov_ret"] = np.log(ibov).diff()
    df["usdb_ret"] = np.log(usdb).diff()
    df["vix"] = vix
    df["vix_change"] = vix.diff()

    df["news_count"] = news["news_count"].astype(float)
    df["news_sent"] = news["news_sent"].astype(float)

    return df.dropna()


# =========================
# RANKING + PLOTS
# =========================
def rank_columns_note():
    return (
        f"Regras do ranking:\n"
        f"- 1º critério: maior ACC@{ACC_TOL_PCT:.0f}% (mais dias dentro de ±{ACC_TOL_PCT:.0f}%)\n"
        f"- 2º critério: menor misses (menos dias fora de ±{ACC_TOL_PCT:.0f}%)\n"
        f"- 3º critério: maior hits (desempate)\n"
        f"- n = {N_FORECAST} pregões (1ª semana de Fev)\n"
    )

def print_rank_top_bottom(ok: pd.DataFrame, acc_col: str):
    if ok is None or ok.empty:
        print("\n[Ranking] Sem tickers OK para rankear.")
        return

    ranked = ok.sort_values([acc_col, "misses", "hits"], ascending=[False, True, False]).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    top5 = ranked.head(5).copy()
    bot5 = ranked.tail(5).copy()

    print("\n" + "="*70)
    print(f"RANKING - TOP 5 MELHORES (ACC@{ACC_TOL_PCT:.0f}%)")
    print("="*70)
    print(rank_columns_note())
    for _, r in top5.iterrows():
        print(
            f"#{int(r['rank'])} - {r['ticker']} (usado: {r['ticker_usado']}) | "
            f"{acc_col}={r[acc_col]:.1f}% | hits={int(r['hits'])}/{int(r['n'])} | "
            f"misses={int(r['misses'])} (fora de {ACC_TOL_PCT:.0f}%)"
        )

    print("\n" + "="*70)
    print(f"RANKING - TOP 5 PIORES (ACC@{ACC_TOL_PCT:.0f}%)")
    print("="*70)
    print(rank_columns_note())
    bot5 = bot5.sort_values("rank", ascending=False)
    for _, r in bot5.iterrows():
        print(
            f"#{int(r['rank'])} - {r['ticker']} (usado: {r['ticker_usado']}) | "
            f"{acc_col}={r[acc_col]:.1f}% | hits={int(r['hits'])}/{int(r['n'])} | "
            f"misses={int(r['misses'])} (fora de {ACC_TOL_PCT:.0f}%)"
        )

    print("\nTabela compacta (Top 5):")
    print(top5[["rank","ticker","ticker_usado",acc_col,"hits","misses","n","jan_vol(ann)"]].to_string(index=False))

    print("\nTabela compacta (Piores 5):")
    print(bot5[["rank","ticker","ticker_usado",acc_col,"hits","misses","n","jan_vol(ann)"]].to_string(index=False))


def plot_summary_acc(ok: pd.DataFrame, acc_col: str, errpct_by_ticker: dict, preds_by_ticker: dict):
    if ok is None or ok.empty:
        return

    ranked = ok.sort_values([acc_col, "misses", "hits"], ascending=[False, True, False]).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    vals = ranked[acc_col].values.astype(float)
    mean_acc = float(np.nanmean(vals))
    median_acc = float(np.nanmedian(vals))

    misses = ranked["misses"].values.astype(float)
    mean_miss = float(np.nanmean(misses))
    median_miss = float(np.nanmedian(misses))

    print("\n===== RESUMO GLOBAL (FOCO ACC@5%) =====")
    print(f"- ACC@{ACC_TOL_PCT:.0f}% média   : {mean_acc:.1f}%")
    print(f"- ACC@{ACC_TOL_PCT:.0f}% mediana : {median_acc:.1f}%")
    print(f"- Média de dias FORA de ±{ACC_TOL_PCT:.0f}% (misses): {mean_miss:.2f} de {N_FORECAST}")
    print(f"- Mediana de dias FORA de ±{ACC_TOL_PCT:.0f}% (misses): {median_miss:.2f} de {N_FORECAST}")

    # 1) Histograma ACC@5%
    plt.figure(figsize=(11, 5.4))
    plt.hist(vals, bins=12, alpha=0.80)
    plt.axvline(mean_acc, linestyle="--", linewidth=2, label=f"Média: {mean_acc:.1f}%")
    plt.axvline(median_acc, linestyle="--", linewidth=2, label=f"Mediana: {median_acc:.1f}%")
    for thr in [40, 60, 80]:
        plt.axvline(thr, linestyle=":", linewidth=1.5, label=f"Referência {thr}%")
    plt.title(
        f"ACC@{ACC_TOL_PCT:.0f}% (Teste: 1ª semana Fev/{YEAR}, {N_FORECAST} pregões)\n"
        f"Definição: % de dias em que a previsão ficou dentro de ±{ACC_TOL_PCT:.0f}% do preço real"
    )
    plt.xlabel(f"{acc_col} (%) — maior é melhor")
    plt.ylabel("Quantidade de ações")
    plt.legend()
    savefig("01_hist_acc5_br50.png")
    plt.show()

    # 2) Top 15 piores misses
    worst_misses = ranked.sort_values(["misses", acc_col], ascending=[False, True]).head(15).copy()
    plt.figure(figsize=(11, 6.2))
    plt.barh(worst_misses["ticker"], worst_misses["misses"])
    plt.gca().invert_yaxis()
    plt.title(
        f"Top 15 - MAIS dias fora de ±{ACC_TOL_PCT:.0f}% (misses)\n"
        f"Definição: misses = dias em que |erro%| > {ACC_TOL_PCT:.0f}% (pior é maior)"
    )
    plt.xlabel(f"Misses (0 a {N_FORECAST}) — menor é melhor")
    plt.ylabel("Ticker")
    for i, v in enumerate(worst_misses["misses"].values):
        plt.text(v + 0.02, i, f"{int(v)}", va="center")
    savefig("02_top15_misses_acc5.png")
    plt.show()

    # 3) Top 15 melhores ACC
    best15 = ranked.head(15).copy()
    plt.figure(figsize=(11, 6.2))
    plt.barh(best15["ticker"][::-1], best15[acc_col][::-1])
    plt.title(
        f"Top 15 - MAIOR {acc_col} (melhor desempenho)\n"
        f"Quanto mais perto de 100%, mais dias dentro da faixa ±{ACC_TOL_PCT:.0f}%"
    )
    plt.xlabel(f"{acc_col} (%) — maior é melhor")
    plt.ylabel("Ticker")
    savefig("03_top15_acc5.png")
    plt.show()

    # 4) Scatter: vol jan x misses
    x = ranked["jan_vol(ann)"].values.astype(float)
    y = ranked["misses"].values.astype(float)
    corr = float(np.corrcoef(x, y)[0, 1]) if np.isfinite(x).all() and np.isfinite(y).all() else np.nan

    m, b = np.polyfit(x, y, 1)
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
    yy = m * xx + b

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y)
    plt.plot(xx, yy, linestyle="--", linewidth=2, label=f"Tendência linear | corr={corr:.2f}")
    plt.title(
        f"Volatilidade de Janeiro vs Dias fora de ±{ACC_TOL_PCT:.0f}%\n"
        f"Intuição: maior volatilidade tende a aumentar a chance de sair da faixa"
    )
    plt.xlabel("Volatilidade anualizada (Janeiro) — maior = mais difícil")
    plt.ylabel(f"Misses (0 a {N_FORECAST}) — menor = melhor")
    plt.legend()
    savefig("04_scatter_misses_vs_vol.png")
    plt.show()

    # 5) Heatmap do erro%
    if len(errpct_by_ticker) > 0:
        tickers_order = ranked["ticker"].tolist()
        dates = list(next(iter(errpct_by_ticker.values())).index)
        mat = np.array([errpct_by_ticker[tk].values for tk in tickers_order], dtype=float)

        vmin = float(np.nanmin(mat))
        vmax = float(np.nanmax(mat))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)

        plt.figure(figsize=(12.5, 9.5))
        plt.imshow(mat, aspect="auto", cmap="coolwarm", norm=norm)
        plt.colorbar(label="Erro % = (Prev - Real) / Real (0% é perfeito)")

        plt.yticks(range(len(tickers_order)), tickers_order, fontsize=7)
        plt.xticks(
            range(N_FORECAST),
            [pd.to_datetime(d).strftime("%d-%b") for d in dates],
            rotation=30, ha="right"
        )

        plt.title(
            f"Heatmap do erro percentual por ticker (Teste: 1ª semana Fev/{YEAR})\n"
            f"Meta: ficar entre -{ACC_TOL_PCT:.0f}% e +{ACC_TOL_PCT:.0f}% (mais perto de 0%, melhor)"
        )
        plt.xlabel("Dia do teste")
        plt.ylabel("Tickers ordenados por ranking (melhores no topo)")
        savefig("05_heatmap_erro_pct_acc5.png")
        plt.show()

    # 6) Real vs Prev: TOP 3 e WORST 3
    best3 = ranked.head(3)["ticker"].tolist()
    worst3 = ranked.tail(3)["ticker"].tolist()

    def _plot_real_vs_pred(tk: str, label: str):
        if tk not in preds_by_ticker:
            return
        dfp = preds_by_ticker[tk].copy()
        real = dfp["real"]
        pred = dfp["pred"]

        ape = _ape_pct(real.values, pred.values)
        hits = int(np.sum(ape <= ACC_TOL_PCT))
        misses_ = int(len(ape) - hits)

        plt.figure(figsize=(9.6, 4.8))
        plt.plot(dfp.index, real.values, marker="o", label="Real")
        plt.plot(dfp.index, pred.values, marker="o", label="Previsto")

        upper = real * (1 + ACC_TOL_PCT/100.0)
        lower = real * (1 - ACC_TOL_PCT/100.0)
        plt.fill_between(dfp.index, lower.values, upper.values, alpha=0.15, label=f"Faixa aceitável ±{ACC_TOL_PCT:.0f}%")

        plt.title(
            f"{label}: {tk} — hits={hits}/{N_FORECAST}, misses={misses_}\n"
            f"Objetivo: previsão dentro da faixa ±{ACC_TOL_PCT:.0f}% do real"
        )
        plt.xlabel("Data (teste)")
        plt.ylabel("Preço")
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=30, ha="right")
        plt.legend()
        savefig(f"06_{label.lower()}_{tk}_real_vs_prev_acc5.png")
        plt.show()

    for tk in best3:
        _plot_real_vs_pred(tk, "BEST")
    for tk in worst3:
        _plot_real_vs_pred(tk, "WORST")


# =========================
# AGENTE IA (Notícias x Erro) + OLLAMA
# =========================
@dataclass
class ImpactSignal:
    date: pd.Timestamp
    flags: List[str]
    score: float

def ollama_generate(prompt: str, model: str = None, temperature: float = 0.2, max_tokens: int = 750) -> Optional[str]:
    if not OLLAMA_ENABLED:
        return None

    model = model or OLLAMA_MODEL
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
        },
    }

    try:
        r = requests.post(url, json=payload, timeout=OLLAMA_TIMEOUT)
        if r.status_code != 200:
            return None
        data = r.json()
        text = (data.get("response") or "").strip()
        return text if text else None
    except Exception:
        return None

class AgentNewsImpactAnalyzer:
    """
    Heurísticas melhoradas:
    - (A) Miss/Erro: APE% e hit/miss
    - (B) Lookback: considera news_count/news_sent/kw_score em D, D-1, D-2
    - (C) Retorno anormal: z-score do retorno real no teste
    - (D) Destoou do mercado: alpha = ret_ativo - ret_ibov (z-score)
    - (E) Palavras-chave relevantes no dia (kw_score)
    -> Produz:
      - tabela por dia com colunas extras (ret_real, z, alpha, alpha_z, kw, lookback_news_pressure)
      - flags por dia
      - narrativa via Ollama (com fallback)
    """
    def __init__(self, tol_pct: float = 5.0):
        self.tol_pct = float(tol_pct)

    def _news_pressure_with_lookback(self, daily_news: pd.DataFrame) -> pd.Series:
        """
        Pressão = soma ponderada no dia + D-1 + D-2:
          pressure = (count_z + 0.7*count_z(-1) + 0.5*count_z(-2))
                   + (abs(sent)*1.5 + 1.0*abs(sent)(-1) + 0.7*abs(sent)(-2))
                   + (kw_score*0.8 + 0.6*kw(-1) + 0.4*kw(-2))
        """
        dn = daily_news.copy()
        dn["count_z"] = zscore(dn["news_count"])
        dn["abs_sent"] = np.abs(dn["news_sent"].astype(float))
        dn["kw"] = dn.get("kw_score", 0.0).astype(float)

        pressure = (
            (dn["count_z"] + 0.7*dn["count_z"].shift(1) + 0.5*dn["count_z"].shift(2)).fillna(0.0) +
            (1.5*dn["abs_sent"] + 1.0*dn["abs_sent"].shift(1) + 0.7*dn["abs_sent"].shift(2)).fillna(0.0) +
            (0.8*dn["kw"] + 0.6*dn["kw"].shift(1) + 0.4*dn["kw"].shift(2)).fillna(0.0)
        )
        return pressure

    def analyze_ticker_window(
        self,
        ticker: str,
        df_pred: pd.DataFrame,       # index datas, col real/pred
        daily_news_test: pd.DataFrame,  # index datas teste, col news_count/news_sent/kw_score
        ibov_close_test: pd.Series   # index datas teste, close do ibov
    ) -> tuple[pd.DataFrame, List[ImpactSignal], str]:
        dfp = df_pred.copy()
        dfp = dfp.join(daily_news_test, how="left")
        for c in ["news_count","news_sent","kw_score"]:
            if c not in dfp.columns:
                dfp[c] = 0.0
        dfp[["news_count","news_sent","kw_score"]] = dfp[["news_count","news_sent","kw_score"]].fillna(0.0)

        # erro
        dfp["error_pct"] = ((dfp["pred"] - dfp["real"]) / dfp["real"]) * 100.0
        dfp["ape_pct"] = np.abs(dfp["error_pct"])
        dfp["hit"] = dfp["ape_pct"] <= self.tol_pct
        dfp["miss"] = ~dfp["hit"]

        # retorno real e anomalia
        dfp["ret_real"] = np.log(dfp["real"]).diff()
        dfp["ret_z"] = zscore(dfp["ret_real"])

        # alpha simples vs ibov
        ib = to_series(ibov_close_test, "ibov").reindex(dfp.index).ffill()
        ib_ret = np.log(ib).diff()
        dfp["alpha"] = dfp["ret_real"] - ib_ret
        dfp["alpha_z"] = zscore(dfp["alpha"])

        # pressão de notícias (lookback)
        pressure = self._news_pressure_with_lookback(dfp[["news_count","news_sent","kw_score"]].copy())
        dfp["news_pressure_lb"] = pressure

        # limiares
        if dfp["news_count"].sum() > 0:
            count_thr = float(np.nanpercentile(dfp["news_count"].values, NEWS_COUNT_PCTL))
        else:
            count_thr = 0.0

        err_thr = max(self.tol_pct, float(np.nanpercentile(dfp["ape_pct"].values, 75)))
        pressure_thr = float(np.nanpercentile(dfp["news_pressure_lb"].values, 75)) if np.isfinite(dfp["news_pressure_lb"]).any() else 0.0

        signals: List[ImpactSignal] = []
        for dt, r in dfp.iterrows():
            flags = []
            score = 0.0

            # Base
            if bool(r["miss"]):
                flags.append("miss_(fora_5%)"); score += 2.0
            if float(r["ape_pct"]) >= err_thr:
                flags.append("erro_alto"); score += 1.0

            # Notícias no dia
            if float(r["news_count"]) >= max(1.0, count_thr) and float(r["news_count"]) > 0:
                flags.append("pico_news_count"); score += 0.8
            if abs(float(r["news_sent"])) >= SENT_ABS_THR and float(r["news_count"]) > 0:
                flags.append("sentimento_forte"); score += 0.8

            # Keywords
            if float(r["kw_score"]) >= KEYWORD_SCORE_THR:
                flags.append("keywords_relevantes"); score += 0.7

            # Lookback news pressure
            if float(r["news_pressure_lb"]) >= pressure_thr and float(r["news_pressure_lb"]) > 0:
                flags.append("pressao_news_lookback"); score += 1.0

            # Retorno anormal / destoou mercado
            rz = r.get("ret_z", np.nan)
            az = r.get("alpha_z", np.nan)
            if np.isfinite(rz) and abs(float(rz)) >= ABRET_Z_THR:
                flags.append("retorno_anormal"); score += 0.9
            if np.isfinite(az) and abs(float(az)) >= ALPHA_Z_THR:
                flags.append("destoou_do_ibov"); score += 0.9

            signals.append(ImpactSignal(date=pd.to_datetime(dt), flags=flags, score=float(score)))

        # suspeito: miss + (pressao_news_lookback ou keywords ou pico/sent forte) + (retorno_anormal ou destoou)
        dfp["_score"] = [s.score for s in signals]
        suspect = dfp[
            (dfp["miss"]) &
            (
                (dfp["news_pressure_lb"] >= pressure_thr) |
                (dfp["kw_score"] >= KEYWORD_SCORE_THR) |
                (dfp["news_count"] >= max(1.0, count_thr)) |
                (np.abs(dfp["news_sent"]) >= SENT_ABS_THR)
            ) &
            (
                (np.abs(dfp["ret_z"]) >= ABRET_Z_THR) |
                (np.abs(dfp["alpha_z"]) >= ALPHA_Z_THR)
            )
        ]

        suspect_days = [pd.to_datetime(x).strftime("%Y-%m-%d") for x in suspect.index.tolist()]
        hits = int(dfp["hit"].sum())
        misses = int(dfp["miss"].sum())

        # correlações rápidas (indicador)
        corr_pressure = np.nan
        try:
            corr_pressure = float(np.corrcoef(dfp["ape_pct"].values.astype(float), dfp["news_pressure_lb"].values.astype(float))[0, 1])
        except Exception:
            pass

        summary = (
            f"Ticker {ticker}: hits={hits}/{len(dfp)}, misses={misses}. "
            f"Heurístico: corr(|erro|, news_pressure_lb)={corr_pressure:.2f}. "
            + (f"Dias suspeitos (miss + news+lookback + choque): {', '.join(suspect_days)}."
               if len(suspect_days) else
               "Sem dias suspeitos fortes (pela combinação news+lookback+choque).")
        )

        # tabela final
        out = dfp[[
            "real","pred","error_pct","ape_pct","hit","miss",
            "news_count","news_sent","kw_score","news_pressure_lb",
            "ret_real","ret_z","alpha","alpha_z"
        ]].copy()

        return out, signals, summary

    def llm_explain_ollama(
        self,
        ticker: str,
        df_day: pd.DataFrame,
        headlines: pd.DataFrame,
        fallback_summary: str
    ) -> str:
        if not OLLAMA_ENABLED:
            return fallback_summary

        head = headlines.copy() if headlines is not None else pd.DataFrame()
        head_txt = "(sem headlines no RSS nesse período)"
        if not head.empty:
            head = head.sort_values(["date"]).tail(AGENT_MAX_HEADLINES_PROMPT)
            lines = []
            for _, r in head.iterrows():
                d = pd.to_datetime(r["date"]).strftime("%Y-%m-%d")
                t = (r.get("title","") or "").strip()
                l = (r.get("link","") or "").strip()
                kw = int(r.get("kw_hits", 0)) if pd.notna(r.get("kw_hits", 0)) else 0
                s = float(r.get("sent", 0.0)) if pd.notna(r.get("sent", 0.0)) else 0.0
                if l:
                    lines.append(f"- {d} | sent={s:+.2f} | kw={kw} | {t} | {l}")
                else:
                    lines.append(f"- {d} | sent={s:+.2f} | kw={kw} | {t}")
            head_txt = "\n".join(lines) if lines else head_txt

        # compacta tabela (5 linhas)
        df_small = df_day.copy()
        df_small = df_small.copy()
        df_small.index = [pd.to_datetime(x).strftime("%Y-%m-%d") for x in df_small.index]

        prompt = f"""
Você é um analista financeiro. Explique, em português e de forma objetiva, o que pode ter acontecido com {ticker}
na 1ª semana de Fevereiro, conectando erros do modelo com possíveis notícias.

Regras:
- NÃO afirme causalidade; use linguagem de hipótese ("pode", "sugere").
- Cite datas específicas do teste.
- Use bullets no formato: "Item - descrição curta".
- Destaque:
  - quais dias tiveram miss (fora de 5%)
  - se houve "pressão de notícias" (lookback D-1/D-2)
  - se o retorno foi anormal (ret_z) ou destoou do IBOV (alpha_z)
  - se keywords sugerem evento (earnings, guidance, downgrade etc.)
- Termine com: "Conclusão - ..."

Tabela por dia (principais colunas):
{df_small.to_string()}

Headlines (filtradas por relevância):
{head_txt}
""".strip()

        out = ollama_generate(prompt, model=OLLAMA_MODEL, temperature=0.2, max_tokens=850)
        return out if out else fallback_summary


def write_ai_explanations_excel(
    path_xlsx: str,
    ranked: pd.DataFrame,
    best3: List[str],
    worst3: List[str],
    preds_by_ticker: Dict[str, pd.DataFrame],
    ctx_ibov_close_all: pd.Series,
    test_start: str,
    test_end: str,
    tol_pct: float
):
    agent = AgentNewsImpactAnalyzer(tol_pct=tol_pct)
    rows_overview = []

    with pd.ExcelWriter(path_xlsx) as w:
        meta = pd.DataFrame([{
            "test_window": f"{test_start} -> {test_end} (primeiros {N_FORECAST} pregões)",
            "tol_pct": tol_pct,
            "best3": ", ".join(best3),
            "worst3": ", ".join(worst3),
            "ollama_enabled": str(OLLAMA_ENABLED),
            "ollama_model": OLLAMA_MODEL,
            "heuristicas": (
                "Item - lookback 2 dias (D-1/D-2) para pressão de notícias\n"
                "Item - retorno anormal (ret_z) no teste\n"
                "Item - destoou do IBOV (alpha_z)\n"
                "Item - keywords relevantes nas headlines\n"
                "Item - pico news_count + sentimento forte + pressão (rank)"
            )
        }])
        meta.to_excel(w, sheet_name="SUMMARY", index=False, startrow=0)

        # Ranking compacto
        startrow = 6
        keep_cols = [c for c in ranked.columns if c in [
            "rank","ticker","ticker_usado",f"ACC@{int(tol_pct)}%","hits","misses","n",
            "jan_vol(ann)","news_count_mean","news_sent_mean"
        ]]
        ranked[keep_cols].head(15).to_excel(w, sheet_name="SUMMARY", index=False, startrow=startrow)

        def _sheet_for(tk: str, label: str):
            if tk not in preds_by_ticker:
                return

            df_pred = preds_by_ticker[tk].copy()
            test_idx = df_pred.index

            # IBOV close no teste (para alpha)
            ibov_test = ctx_ibov_close_all.reindex(test_idx).ffill()

            # notícias no teste + lookback para headlines (um pouco antes)
            lookback_start = (pd.to_datetime(test_start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            daily_news_all, headlines = build_daily_news_features_with_headlines(
                tk, lookback_start, test_end, max_per_day=HEADLINES_MAX_PER_DAY
            )

            daily_news_test = daily_news_all.reindex(test_idx).fillna(0.0)

            df_day, signals, heuristic_summary = agent.analyze_ticker_window(
                ticker=tk,
                df_pred=df_pred,
                daily_news_test=daily_news_test,
                ibov_close_test=ibov_test
            )

            # headlines apenas no período do teste (para excel/prompt)
            h = headlines.copy()
            if h is not None and not h.empty:
                h = h[(h["date"] >= pd.to_datetime(test_start)) & (h["date"] <= pd.to_datetime(test_end))].copy()

            final_text = agent.llm_explain_ollama(
                ticker=tk,
                df_day=df_day,
                headlines=h,
                fallback_summary=heuristic_summary
            )

            sheet = f"{label}_{tk[:6]}"
            out = df_day.copy()
            out.index = [pd.to_datetime(x).strftime("%Y-%m-%d") for x in out.index]
            out.to_excel(w, sheet_name=sheet, startrow=0)

            # narrativa
            pd.DataFrame([{"agent_summary": final_text}]).to_excel(w, sheet_name=sheet, index=False, startrow=len(out)+3)

            # flags por dia
            flags_rows = []
            for s in signals:
                flags_rows.append({
                    "date": s.date.strftime("%Y-%m-%d"),
                    "score": s.score,
                    "flags": ", ".join(s.flags) if s.flags else ""
                })
            pd.DataFrame(flags_rows).to_excel(w, sheet_name=sheet, index=False, startrow=len(out)+6)

            # headlines
            if h is None or h.empty:
                hh = pd.DataFrame([{"date": "", "sent": "", "kw_hits": "", "title": "(sem headlines no RSS nesse período)", "link": ""}])
            else:
                hh = h[["date","sent","kw_hits","title","link"]].copy()
                hh["date"] = hh["date"].apply(lambda x: pd.to_datetime(x).strftime("%Y-%m-%d"))
            hh.to_excel(w, sheet_name=sheet, index=False, startrow=len(out)+10+len(flags_rows))

            # overview
            rows_overview.append({
                "grupo": label,
                "ticker": tk,
                "hits": int(df_day["hit"].sum()),
                "misses": int(df_day["miss"].sum()),
                "max_APE(%)": float(np.nanmax(df_day["ape_pct"].values)),
                "mean_APE(%)": float(np.nanmean(df_day["ape_pct"].values)),
                "max_news_pressure": float(np.nanmax(df_day["news_pressure_lb"].values)),
                "heuristic_summary": heuristic_summary,
            })

        for tk in best3:
            _sheet_for(tk, "BEST")
        for tk in worst3:
            _sheet_for(tk, "WORST")

        if rows_overview:
            pd.DataFrame(rows_overview).to_excel(w, sheet_name="AGENT_OVERVIEW", index=False)

    return path_xlsx


# =========================
# MAIN
# =========================
def main():
    train_start = "2025-01-01"
    train_end   = "2026-01-31"
    test_start  = f"{YEAR}-02-01"
    test_end    = f"{YEAR}-02-15"

    start_all = train_start
    end_all   = test_end

    # -------------------------
    # BAIXA CONTEXTO (IBOV, USD, VIX)
    # -------------------------
    ctx_ibov, st1 = safe_download_close(CTX_TICKERS["ibov"], start_all, end_all)
    ctx_usdb, st2 = safe_download_close(CTX_TICKERS["usdb"], start_all, end_all)
    ctx_vix,  st3 = safe_download_close(CTX_TICKERS["vix"],  start_all, end_all)

    if ctx_ibov.empty or ctx_usdb.empty or ctx_vix.empty:
        raise ValueError(f"Falha ao baixar contexto externo. status: {st1}, {st2}, {st3}")

    rows = []
    preds_by_ticker = {}
    errpct_by_ticker = {}

    # -------------------------
    # LOOP TICKERS
    # -------------------------
    for tk in TOP50_BR:
        price, st = safe_download_close(tk, start_all, end_all)
        if price.empty:
            rows.append({"ticker": tk, "ticker_usado": "", "status": st})
            continue

        ticker_used = tk
        if st.startswith("ok_alt:"):
            ticker_used = st.split(":", 1)[1]

        # -------------------------
        # SPLIT TREINO vs TESTE
        # -------------------------
        train_price = price[(price.index >= train_start) & (price.index <= train_end)].asfreq("B").ffill()
        feb_price = price[(price.index >= test_start) & (price.index < test_end)].asfreq("B").dropna().iloc[:N_FORECAST].copy()

        if len(train_price.dropna()) < 150 or len(feb_price) < N_FORECAST:
            rows.append({"ticker": tk, "ticker_usado": ticker_used, "status": "poucos_dados"})
            continue

        # params auto
        n_ret_lags = auto_k(len(train_price.dropna()), RET_LAGS_PREF)
        n_price_lags = auto_k(len(train_price.dropna()), PRICE_LAGS_PREF)
        vol_window = auto_k(len(train_price.dropna()), VOL_WINDOW_PREF)

        # contexto alinhado ao treino
        ctx_ibov_tr = ctx_ibov.reindex(train_price.index).ffill()
        ctx_usdb_tr = ctx_usdb.reindex(train_price.index).ffill()
        ctx_vix_tr  = ctx_vix.reindex(train_price.index).ffill()

        # notícias (treino inteiro) - mantém igual
        news_daily = build_daily_news_features(ticker_used, train_start, train_end).reindex(train_price.index).fillna(0.0)

        # features de treino
        feat_train = make_features(
            train_price, ctx_ibov_tr, ctx_usdb_tr, ctx_vix_tr,
            news_daily, n_ret_lags, n_price_lags, vol_window
        )

        if len(feat_train) < 80:
            rows.append({"ticker": tk, "ticker_usado": ticker_used, "status": "features_insuf"})
            continue

        X_train = feat_train.drop(columns=["y"])
        y_train = feat_train["y"]

        # TREINO XGBOOST
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X_train, y_train)

        # INFERÊNCIA WALK-FORWARD (5 pregões)
        history_price = train_price.copy()
        history_ibov = ctx_ibov_tr.copy()
        history_usdb = ctx_usdb_tr.copy()
        history_vix  = ctx_vix_tr.copy()

        # congela news no futuro
        if FREEZE_NEWS_FEATURES == "zero":
            news_future = {"news_count": 0.0, "news_sent": 0.0}
        else:
            last_row = news_daily.iloc[-1]
            news_future = {"news_count": float(last_row["news_count"]), "news_sent": float(last_row["news_sent"])}

        news_ext = news_daily.copy()
        for dt in feb_price.index:
            news_ext.loc[dt] = news_future
        news_ext = news_ext.sort_index()

        preds = []
        for dt in feb_price.index:
            feat_hist = make_features(
                history_price, history_ibov, history_usdb, history_vix,
                news_ext, n_ret_lags, n_price_lags, vol_window
            )

            X_last = feat_hist.drop(columns=["y"]).iloc[[-1]]
            r_hat = float(model.predict(X_last)[0])

            last_price = float(history_price.iloc[-1])
            next_price = last_price * float(np.exp(r_hat))

            preds.append(next_price)
            history_price = pd.concat([history_price, pd.Series([next_price], index=[dt])])

            # contexto: segura último (sem olhar futuro)
            history_ibov = pd.concat([history_ibov, pd.Series([float(history_ibov.iloc[-1])], index=[dt])])
            history_usdb = pd.concat([history_usdb, pd.Series([float(history_usdb.iloc[-1])], index=[dt])])
            history_vix  = pd.concat([history_vix,  pd.Series([float(history_vix.iloc[-1])],  index=[dt])])

        preds = pd.Series(preds, index=feb_price.index, name="pred")

        # ACC@5%
        acc, hits, misses, n = acc_at_pct(feb_price, preds, tol_pct=ACC_TOL_PCT)
        aux = calc_aux_metrics(feb_price, preds)

        # vol jan anualizada
        jan_slice = train_price[(train_price.index >= "2026-01-01") & (train_price.index <= "2026-01-31")].dropna()
        jan_ret = np.log(jan_slice).diff().dropna()
        jan_vol = float(jan_ret.std() * np.sqrt(252)) if len(jan_ret) > 5 else np.nan

        rows.append({
            "ticker": tk,
            "ticker_usado": ticker_used,
            "status": "ok",
            f"ACC@{ACC_TOL_PCT:.0f}%": float(acc),
            "hits": int(hits),
            "misses": int(misses),
            "n": int(n),

            # AUX
            "MAE": aux["MAE"],
            "RMSE": aux["RMSE"],
            "MAPE(%)": aux["MAPE(%)"],

            "jan_vol(ann)": jan_vol,
            "news_count_mean": float(news_daily["news_count"].mean()),
            "news_sent_mean": float(news_daily["news_sent"].mean()),
        })

        preds_by_ticker[tk] = pd.concat([feb_price.rename("real"), preds.rename("pred")], axis=1)
        errpct_by_ticker[tk] = ((preds - feb_price) / feb_price) * 100.0

    # -------------------------
    # RESULTADOS
    # -------------------------
    res = pd.DataFrame(rows)
    res.to_csv("br_top50_resultados.csv", index=False)

    ok = res[res["status"] == "ok"].copy()
    falhas = res[res["status"] != "ok"].copy()

    acc_col = f"ACC@{ACC_TOL_PCT:.0f}%"
    ok = ok.sort_values([acc_col, "misses", "hits"], ascending=[False, True, False])

    # CONSOLE
    print("\n===== RESUMO EXECUÇÃO =====")
    print(f"Total tickers: {len(TOP50_BR)}")
    print(f"OK: {len(ok)} | Falhas: {len(res) - len(ok)}")

    if len(falhas) > 0:
        print("\n===== O QUE DEU ERRADO (FALHAS) =====")
        print("Legenda rápida:")
        print("- falha_download : não conseguiu baixar preço no Yahoo")
        print("- poucos_dados   : não tinha histórico suficiente ou não tinha 5 pregões no teste")
        print("- features_insuf : após montar features, sobraram poucas linhas úteis\n")
        print(falhas[["ticker","ticker_usado","status"]].head(50).to_string(index=False))

        print("\nResumo por tipo de falha:")
        print(falhas["status"].value_counts().to_string())

    print("\n===== RESUMO GLOBAL =====")
    print(f"Treino: {train_start} -> {train_end} | Teste: 1ª semana Fev/{YEAR} ({N_FORECAST} pregões)")
    print(f"Meta/faixa: ficar dentro de ±{ACC_TOL_PCT:.0f}%")

    total_hits = int(ok["hits"].sum()) if len(ok) else 0
    total_miss = int(ok["misses"].sum()) if len(ok) else 0
    total_n = int(ok["n"].sum()) if len(ok) else 0
    acc_global = (total_hits / total_n * 100.0) if total_n > 0 else np.nan

    print("\n--- ACERTIVIDADE (ACC@5%) ---")
    print(f"ACC@{ACC_TOL_PCT:.0f}% GLOBAL: {acc_global:.1f}%")
    print(f"Dentro de 5% (hits): {total_hits}")
    print(f"Fora de 5% (misses): {total_miss}")
    print(f"Total de pontos avaliados: {total_n}")

    if len(ok) > 0:
        print_rank_top_bottom(ok, acc_col)

    # -------------------------
    # EXCEL principal
    # -------------------------
    with pd.ExcelWriter("br_top50_resultados.xlsx") as w:
        res.to_excel(w, sheet_name="RESUMO_GERAL", index=False)
        ok.to_excel(w, sheet_name="SOMENTE_OK", index=False)
        falhas.to_excel(w, sheet_name="FALHAS", index=False)

        ranked = ok.sort_values([acc_col, "misses", "hits"], ascending=[False, True, False]).copy()
        ranked.insert(0, "rank", range(1, len(ranked) + 1))

        ranked.to_excel(w, sheet_name="RANKING_GERAL", index=False)
        ranked.head(15).to_excel(w, sheet_name="TOP15_MELHORES", index=False)
        ranked.tail(15).to_excel(w, sheet_name="TOP15_PIORES", index=False)

        ranked[ranked["misses"] > 0].sort_values(["misses", acc_col], ascending=[False, True]).to_excel(
            w, sheet_name="MAIS_MISSES", index=False
        )

        best = ranked["ticker"].head(5).tolist()
        worst = ranked["ticker"].tail(5).tolist()
        for tk in best:
            if tk in preds_by_ticker:
                preds_by_ticker[tk].to_excel(w, sheet_name=f"BEST_{tk[:6]}")
        for tk in worst:
            if tk in preds_by_ticker:
                preds_by_ticker[tk].to_excel(w, sheet_name=f"WORST_{tk[:6]}")

    # -------------------------
    # AGENTE IA: Excel explicativo (3 melhores / 3 piores) - MELHORADO
    # -------------------------
    if len(ok) > 0:
        ranked2 = ok.sort_values([acc_col, "misses", "hits"], ascending=[False, True, False]).copy()
        ranked2.insert(0, "rank", range(1, len(ranked2) + 1))
        
        all_ok = ranked2["ticker"].tolist()

        ai_xlsx = write_ai_explanations_excel(
            path_xlsx="br_top50_ai_explicacoes.xlsx",
            ranked=ranked2,
            best3=all_ok,
            worst3=[],   # vazio
            preds_by_ticker=preds_by_ticker,
            ctx_ibov_close_all=ctx_ibov,
            test_start=test_start,
            test_end=test_end,
            tol_pct=ACC_TOL_PCT
        )

        print("\n[AGENTE IA] Excel explicativo gerado:")
        print(f"- {ai_xlsx}")
        print(f"[AGENTE IA] Ollama: enabled={OLLAMA_ENABLED} | model={OLLAMA_MODEL} | url={OLLAMA_URL}")
        print("[AGENTE IA] Heurísticas ativas:")
        print(f"- Item - Lookback {LOOKBACK_DAYS} dias (pressão de notícias)")
        print(f"- Item - Retorno anormal (|ret_z| >= {ABRET_Z_THR})")
        print(f"- Item - Destoou do IBOV (|alpha_z| >= {ALPHA_Z_THR})")
        print(f"- Item - Keywords relevantes (kw_score >= {KEYWORD_SCORE_THR})")
        print(f"- Item - Pico news_count (pctl {NEWS_COUNT_PCTL}) e sentimento forte (|sent| >= {SENT_ABS_THR})")

    # -------------------------
    # GRÁFICOS
    # -------------------------
    if len(ok) > 0:
        plot_summary_acc(ok, acc_col, errpct_by_ticker, preds_by_ticker)

    print("\nArquivos gerados:")
    print("- br_top50_resultados.csv")
    print("- br_top50_resultados.xlsx")
    print("- br_top50_ai_explicacoes.xlsx  (3 melhores + 3 piores com heurísticas melhoradas + Ollama)")
    print("- 01_hist_acc5_br50.png")
    print("- 02_top15_misses_acc5.png")
    print("- 03_top15_acc5.png")
    print("- 04_scatter_misses_vs_vol.png")
    print("- 05_heatmap_erro_pct_acc5.png")
    print("- 06_best_<TICKER>_real_vs_prev_acc5.png (Top 3)")
    print("- 06_worst_<TICKER>_real_vs_prev_acc5.png (Piores 3)")


if __name__ == "__main__":
    main()