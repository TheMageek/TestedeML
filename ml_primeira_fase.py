import warnings
warnings.filterwarnings("ignore")

import contextlib
import io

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


# =========================
# CONFIG
# =========================
YEAR = 2026
N_FORECAST = 5
META_MAPE = 2.0  # linha de referência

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

FREEZE_NEWS_FEATURES = "last"  # "last" ou "zero"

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


def calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_t = np.asarray(y_true).reshape(-1)
    y_p = np.asarray(y_pred).reshape(-1)
    mae = mean_absolute_error(y_t, y_p)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mape = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}


def safe_download_close(ticker: str, start: str, end: str) -> tuple[pd.Series, str]:
    """
    Retorna (serie_preco, status_string).
    - silencia prints do yfinance
    - usa auto_adjust=True
    - tenta fallback .SAO (às vezes Yahoo aceita)
    """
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


# =========================
# NOTÍCIAS (Yahoo RSS + VADER) - Janeiro apenas
# =========================
def fetch_yahoo_rss_headlines(ticker: str) -> pd.DataFrame:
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

        title = getattr(e, "title", "")
        summary = getattr(e, "summary", "")
        text = f"{title}. {summary}".strip()
        rows.append({"date": dt.normalize(), "text": text})

    if not rows:
        return pd.DataFrame(columns=["date", "text"])
    return pd.DataFrame(rows)


def build_daily_news_features(ticker: str, year: int) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()
    news = fetch_yahoo_rss_headlines(ticker)

    idx = pd.date_range(f"{year}-01-01", f"{year}-01-31", freq="B")
    if news.empty:
        return pd.DataFrame({"news_count": 0.0, "news_sent": 0.0}, index=idx)

    news = news[(news["date"].dt.year == year) & (news["date"].dt.month == 1)].copy()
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
# VISUALIZAÇÃO: GRÁFICOS + TABELAS “AUTOEXPLICATIVAS”
# =========================
def plot_summary(ok: pd.DataFrame, errpct_by_ticker: dict, preds_by_ticker: dict):
    # Tabelas úteis
    top10 = ok.sort_values("MAPE(%)").head(10)
    worst10 = ok.sort_values("MAPE(%)").tail(10)
    stats = ok["MAPE(%)"].describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).to_frame("MAPE(%)")

    # Métricas globais
    vals = ok["MAPE(%)"].values
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    pct_le_2 = float((ok["MAPE(%)"] <= META_MAPE).mean() * 100)
    pct_le_3 = float((ok["MAPE(%)"] <= 3.0).mean() * 100)
    pct_le_4 = float((ok["MAPE(%)"] <= 4.0).mean() * 100)

    # -------------------------
    # 0) TABELA RESUMO NO CONSOLE
    # -------------------------
    print("\n===== RESUMO GLOBAL (MAPE%) =====")
    print(f"Média   : {mean_val:.2f}%")
    print(f"Mediana : {median_val:.2f}%")
    print(f"<= 2%   : {pct_le_2:.1f}% das ações")
    print(f"<= 3%   : {pct_le_3:.1f}% das ações")
    print(f"<= 4%   : {pct_le_4:.1f}% das ações")
    print("\n===== Estatísticas (describe) =====")
    print(stats)
    print("\n===== Top 10 =====")
    print(top10[["ticker","ticker_usado","MAPE(%)","MAE","RMSE","jan_vol(ann)","news_count_mean","news_sent_mean"]])
    print("\n===== Worst 10 =====")
    print(worst10[["ticker","ticker_usado","MAPE(%)","MAE","RMSE","jan_vol(ann)","news_count_mean","news_sent_mean"]])

    # -------------------------
    # 1) HISTOGRAMA “EXPLICATIVO”
    # -------------------------
    plt.figure(figsize=(10.5, 5.2))
    plt.hist(vals, bins=12, alpha=0.75)
    plt.axvline(mean_val, linestyle="--", linewidth=2, label=f"Média = {mean_val:.2f}%")
    plt.axvline(median_val, linestyle="--", linewidth=2, label=f"Mediana = {median_val:.2f}%")
    plt.axvline(META_MAPE, linestyle=":", linewidth=2, label=f"Meta = {META_MAPE:.0f}%")

    # Faixa “boa” (0–2%)
    plt.axvspan(0, META_MAPE, alpha=0.10, label="Zona desejável (<= 2%)")

    plt.title("Distribuição do Erro (MAPE%) - BR50\nTreino: Jan | Teste: 1ª semana de Fev (5 pregões)")
    plt.xlabel("MAPE (%)")
    plt.ylabel("Quantidade de ações")
    plt.legend()
    savefig("hist_mape_br50_melhorado.png")
    plt.show()

    # -------------------------
    # 2) BOXPLOT “EXPLICATIVO”
    # -------------------------
    plt.figure(figsize=(9, 5))
    bp = plt.boxplot(vals, vert=True, showmeans=True)

    plt.axhline(META_MAPE, linestyle=":", linewidth=2, label=f"Meta = {META_MAPE:.0f}%")
    plt.title("Boxplot do MAPE (%) - BR50\n(Com média e meta 2%)")
    plt.ylabel("MAPE (%)")

    # Texto com estatísticas principais
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    p90 = float(np.percentile(vals, 90))
    txt = (
        f"Média: {mean_val:.2f}%\n"
        f"Mediana: {median_val:.2f}%\n"
        f"Q1–Q3: {q1:.2f}% – {q3:.2f}%\n"
        f"P90: {p90:.2f}%\n"
        f"<=2%: {pct_le_2:.1f}%"
    )
    plt.text(1.12, np.max(vals)*0.95, txt, va="top")
    plt.legend(loc="lower right")
    savefig("box_mape_br50_melhorado.png")
    plt.show()

    # -------------------------
    # 3) TOP 15 (BARRA HORIZONTAL)
    # -------------------------
    top15 = ok.sort_values("MAPE(%)").head(15).copy()
    plt.figure(figsize=(10, 6))
    plt.barh(top15["ticker"], top15["MAPE(%)"])
    plt.axvline(META_MAPE, linestyle=":", linewidth=2, label=f"Meta = {META_MAPE:.0f}%")
    plt.gca().invert_yaxis()
    plt.title("Top 15 - Menor MAPE(%) (melhores previsões)\nQuanto menor, melhor")
    plt.xlabel("MAPE (%)")
    plt.ylabel("Ticker")
    plt.legend()
    savefig("top15_mape_br50_melhorado.png")
    plt.show()

    # -------------------------
    # 4) SCATTER (VOL x MAPE) + TRENDLINE + CORRELAÇÃO
    # -------------------------
    x = ok["jan_vol(ann)"].values.astype(float)
    y = ok["MAPE(%)"].values.astype(float)
    corr = float(np.corrcoef(x, y)[0, 1])

    # Trendline simples (polyfit)
    m, b = np.polyfit(x, y, 1)
    xx = np.linspace(np.min(x), np.max(x), 100)
    yy = m * xx + b

    plt.figure(figsize=(9.5, 6))
    plt.scatter(x, y)
    plt.plot(xx, yy, linestyle="--", linewidth=2, label=f"Tendência (linear) | corr={corr:.2f}")
    plt.axhline(META_MAPE, linestyle=":", linewidth=2, label=f"Meta = {META_MAPE:.0f}%")

    plt.title("MAPE(%) vs Volatilidade anualizada de Janeiro (BR50)\nRegra geral: maior vol -> maior erro")
    plt.xlabel("Volatilidade anualizada - Janeiro")
    plt.ylabel("MAPE (%) - 1ª semana de Fevereiro")
    plt.legend()
    savefig("scatter_mape_vs_vol_br50_melhorado.png")
    plt.show()

    # -------------------------
    # 5) GRUPOS DE VOLATILIDADE (BAIXA / MÉDIA / ALTA)
    # -------------------------
    tmp = ok.copy()
    tmp["vol_group"] = pd.qcut(tmp["jan_vol(ann)"], 3, labels=["Baixa vol", "Média vol", "Alta vol"])
    grp_mean = tmp.groupby("vol_group")["MAPE(%)"].mean().reindex(["Baixa vol", "Média vol", "Alta vol"])

    plt.figure(figsize=(8.5, 5))
    plt.bar(grp_mean.index.astype(str), grp_mean.values)
    plt.axhline(META_MAPE, linestyle=":", linewidth=2, label=f"Meta = {META_MAPE:.0f}%")
    plt.title("Erro médio (MAPE%) por Grupo de Volatilidade (Jan)\nExplica por que algumas ações ficam bem piores")
    plt.xlabel("Grupo (por volatilidade)")
    plt.ylabel("MAPE (%) médio")
    plt.legend()
    savefig("mape_por_grupo_vol_br50.png")
    plt.show()

    # -------------------------
    # 6) HEATMAP DE ERRO % (CENTRADO EM ZERO)
    # -------------------------
    if len(errpct_by_ticker) > 0:
        tickers_order = ok.sort_values("MAPE(%)")["ticker"].tolist()
        dates = list(next(iter(errpct_by_ticker.values())).index)

        mat = np.array([errpct_by_ticker[tk].values for tk in tickers_order], dtype=float)

        # centrado no zero
        vmin = float(np.nanmin(mat))
        vmax = float(np.nanmax(mat))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)

        plt.figure(figsize=(12, 9))
        plt.imshow(mat, aspect="auto", cmap="coolwarm", norm=norm)
        plt.colorbar(label="Erro % = (Prev - Real) / Real")

        plt.yticks(range(len(tickers_order)), tickers_order, fontsize=7)
        plt.xticks(
            range(N_FORECAST),
            [pd.to_datetime(d).strftime("%d-%b") for d in dates],
            rotation=30, ha="right"
        )

        plt.title("Heatmap do Erro Percentual (centrado em 0)\nAzul=prev menor | Vermelho=prev maior | Branco≈0")
        plt.xlabel("Dia (1ª semana de Fev)")
        plt.ylabel("Ticker (ordenado: melhor -> pior MAPE)")
        savefig("heatmap_erro_pct_br50_melhorado.png")
        plt.show()

    # -------------------------
    # 7) EXTRAS: “Piores 5” real vs previsto (gráfico fácil)
    # -------------------------
    worst5 = ok.sort_values("MAPE(%)").tail(5)["ticker"].tolist()
    for tk in worst5:
        if tk not in preds_by_ticker:
            continue
        dfp = preds_by_ticker[tk].copy()
        plt.figure(figsize=(9, 4.5))
        plt.plot(dfp.index, dfp["real"].values, marker="o", label="Real")
        plt.plot(dfp.index, dfp["pred"].values, marker="o", label="Previsto")
        plt.title(f"{tk} - Real vs Previsto (1ª semana Fev)\nAjuda a ver “onde” o modelo erra")
        plt.xlabel("Data")
        plt.ylabel("Preço")
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=30, ha="right")
        plt.legend()
        savefig(f"worst5_{tk}_real_vs_prev.png")
        plt.show()


# =========================
# MAIN
# =========================
def main():
    start = f"{YEAR}-01-01"
    end = f"{YEAR}-02-15"

    # contexto externo
    ctx_ibov, st1 = safe_download_close(CTX_TICKERS["ibov"], start, end)
    ctx_usdb, st2 = safe_download_close(CTX_TICKERS["usdb"], start, end)
    ctx_vix,  st3 = safe_download_close(CTX_TICKERS["vix"], start, end)

    if ctx_ibov.empty or ctx_usdb.empty or ctx_vix.empty:
        raise ValueError(f"Falha ao baixar contexto externo. status: {st1}, {st2}, {st3}")

    # janeiro (treino)
    ctx_ibov_jan = ctx_ibov[ctx_ibov.index.month == 1].asfreq("B").ffill()
    ctx_usdb_jan = ctx_usdb[ctx_usdb.index.month == 1].asfreq("B").ffill()
    ctx_vix_jan  = ctx_vix[ctx_vix.index.month == 1].asfreq("B").ffill()

    rows = []
    preds_by_ticker = {}
    errpct_by_ticker = {}

    for tk in TOP50_BR:
        price, st = safe_download_close(tk, start, end)
        if price.empty:
            rows.append({"ticker": tk, "ticker_usado": "", "status": st})
            continue

        ticker_used = tk
        if st.startswith("ok_alt:"):
            ticker_used = st.split(":", 1)[1]

        jan_price = price[price.index.month == 1].asfreq("B").ffill()
        feb_price = price[price.index.month == 2].iloc[:N_FORECAST].copy()

        if len(jan_price) < 12 or len(feb_price) < N_FORECAST:
            rows.append({"ticker": tk, "ticker_usado": ticker_used, "status": "poucos_dados"})
            continue

        n_ret_lags = auto_k(len(jan_price), RET_LAGS_PREF)
        n_price_lags = auto_k(len(jan_price), PRICE_LAGS_PREF)
        vol_window = auto_k(len(jan_price), VOL_WINDOW_PREF)

        # notícias por ticker (só janeiro)
        news_daily = build_daily_news_features(ticker_used, YEAR)

        feat_jan = make_features(
            jan_price, ctx_ibov_jan, ctx_usdb_jan, ctx_vix_jan,
            news_daily, n_ret_lags, n_price_lags, vol_window
        )

        if len(feat_jan) < 8:
            rows.append({"ticker": tk, "ticker_usado": ticker_used, "status": "features_insuf"})
            continue

        X_train = feat_jan.drop(columns=["y"])
        y_train = feat_jan["y"]

        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X_train, y_train)

        # congelar notícias + contexto em fevereiro (sem olhar o futuro)
        history_price = jan_price.copy()
        history_ibov = ctx_ibov_jan.copy()
        history_usdb = ctx_usdb_jan.copy()
        history_vix  = ctx_vix_jan.copy()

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
            # contexto em fevereiro: mantém último valor conhecido (naive, sem futuro)
            history_ibov = pd.concat([history_ibov, pd.Series([float(history_ibov.iloc[-1])], index=[dt])])
            history_usdb = pd.concat([history_usdb, pd.Series([float(history_usdb.iloc[-1])], index=[dt])])
            history_vix  = pd.concat([history_vix,  pd.Series([float(history_vix.iloc[-1])],  index=[dt])])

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

        preds = pd.Series(preds, index=feb_price.index, name="pred")
        m = calc_metrics(feb_price, preds)

        # vol jan anualizada
        jan_ret = np.log(jan_price).diff().dropna()
        jan_vol = float(jan_ret.std() * np.sqrt(252)) if len(jan_ret) > 5 else np.nan

        rows.append({
            "ticker": tk,
            "ticker_usado": ticker_used,
            "status": "ok",
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "MAPE(%)": m["MAPE(%)"],
            "jan_vol(ann)": jan_vol,
            "news_count_mean": float(news_daily["news_count"].mean()),
            "news_sent_mean": float(news_daily["news_sent"].mean()),
        })

        preds_by_ticker[tk] = pd.concat([feb_price.rename("real"), preds.rename("pred")], axis=1)
        errpct_by_ticker[tk] = ((preds - feb_price) / feb_price) * 100.0

    res = pd.DataFrame(rows)
    res.to_csv("br_top50_resultados.csv", index=False)

    ok = res[res["status"] == "ok"].copy().sort_values("MAPE(%)")
    falhas = res[res["status"] != "ok"].copy()

    print("\n===== RESUMO EXECUÇÃO =====")
    print(f"Total tickers: {len(TOP50_BR)}")
    print(f"OK: {len(ok)} | Falhas: {len(res) - len(ok)}")
    if len(falhas) > 0:
        print("\nFalhas (amostra):")
        print(falhas[["ticker","status"]].head(20))

    # Excel completo + abas extras
    with pd.ExcelWriter("br_top50_resultados.xlsx") as w:
        res.to_excel(w, sheet_name="resumo_geral", index=False)
        ok.to_excel(w, sheet_name="somente_ok", index=False)
        falhas.to_excel(w, sheet_name="falhas", index=False)

        # Top / Worst
        ok.head(15).to_excel(w, sheet_name="TOP15", index=False)
        ok.tail(15).to_excel(w, sheet_name="WORST15", index=False)

        # Real vs Prev para top5 e worst5
        best = ok["ticker"].head(5).tolist()
        worst = ok["ticker"].tail(5).tolist()
        for tk in best:
            if tk in preds_by_ticker:
                preds_by_ticker[tk].to_excel(w, sheet_name=f"BEST_{tk[:6]}")
        for tk in worst:
            if tk in preds_by_ticker:
                preds_by_ticker[tk].to_excel(w, sheet_name=f"WORST_{tk[:6]}")

    # Gráficos + prints
    if len(ok) > 0:
        plot_summary(ok, errpct_by_ticker, preds_by_ticker)

    print("\nArquivos gerados (melhorados):")
    print("- br_top50_resultados.csv")
    print("- br_top50_resultados.xlsx")
    print("- hist_mape_br50_melhorado.png")
    print("- box_mape_br50_melhorado.png")
    print("- top15_mape_br50_melhorado.png")
    print("- scatter_mape_vs_vol_br50_melhorado.png")
    print("- mape_por_grupo_vol_br50.png")
    print("- heatmap_erro_pct_br50_melhorado.png")
    print("- worst5_<TICKER>_real_vs_prev.png (para os 5 piores)")

if __name__ == "__main__":
    main()
