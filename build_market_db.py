# build_market_db.py
# ============================================================
# Cria/atualiza um SQLite com preços (Yahoo Finance / yfinance)
# + contexto externo (IBOV, USD/BRL, VIX).
#
# MELHORIAS:
# - Migração automática da tabela prices (ADD COLUMN se faltar)
# - Download robusto:
#   * bulk -> fallback individual
#   * individual: yf.download -> fallback yf.Ticker().history
#   * retry com backoff
# - Relatório detalhado NO CONSOLE:
#   * etapa (bulk/single_download/single_history)
#   * tentativas
#   * erro/empty
# - Silencia spam do yfinance durante downloads
#
# Requisitos:
#   pip install -U yfinance pandas numpy
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import time
import sqlite3
import contextlib
import io
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import yfinance as yf


# =========================
# CONFIG
# =========================
DB_PATH = "market_cache.sqlite"

START = "2025-12-01"
END   = "2026-02-15"

BATCH_SIZE = 10
SLEEP_BETWEEN_BATCHES = 2


SINGLE_RETRIES = 10
SINGLE_BACKOFF_BASE = 1

CONTEXT_TICKERS = {
    "ibov": "^BVSP",
    "usdb": "BRL=X",   
    "vix":  "^VIX",
}

TOP50_BR = [
    "ABEV3.SA","BBAS3.SA","BBDC3.SA","BBDC4.SA","BBSE3.SA",
    "BPAC11.SA","BRAP4.SA","BRFS3.SA","BRKM5.SA","CCRO3.SA",
    "CIEL3.SA","CMIG4.SA","COGN3.SA","CPLE6.SA","CRFB3.SA",
    "CSAN3.SA","CSNA3.SA","CVCB3.SA","CYRE3.SA","ECOR3.SA",
    "EGIE3.SA","ELET3.SA","ELET6.SA","EMBR3.SA","ENBR3.SA",
    "ENGI11.SA","EQTL3.SA","EZTC3.SA","GGBR4.SA","GOAU4.SA",
    "GOLL4.SA","HAPV3.SA","HYPE3.SA","IRBR3.SA","ITSA4.SA",
    "ITUB4.SA","JBSS3.SA","KLBN11.SA","LREN3.SA","MGLU3.SA",
    "MRFG3.SA","MULT3.SA","NTCO3.SA","PETR3.SA","PETR4.SA",
    "PRIO3.SA","RAIL3.SA","RENT3.SA","SUZB3.SA","VALE3.SA",
]


# =========================
# LOG / REPORT HELPERS
# =========================
def _short_err(e: Exception, limit: int = 160) -> str:
    msg = str(e).replace("\n", " ").strip()
    if len(msg) > limit:
        msg = msg[:limit-3] + "..."
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__

def print_fail_report(df_fail_detail: pd.DataFrame):
    if df_fail_detail is None or df_fail_detail.empty:
        print("\n===== RELATÓRIO FALHAS (detalhado) =====")
        print("Nenhuma falha 🎉")
        return

    print("\n===== RELATÓRIO FALHAS (detalhado) =====")
    print("Campos:")
    print("- stage: BULK | SINGLE_DOWNLOAD | SINGLE_HISTORY")
    print("- attempt: tentativa (1..N)")
    print("- result: EMPTY (sem dados) | EXC (exceção) | FAIL (todas tentativas falharam)")
    print("- info: mensagem curta do erro (se houver)\n")

    # resumo por ticker (último registro)
    last = df_fail_detail.sort_values(["ticker", "ts"]).groupby("ticker").tail(1)
    print("Resumo final por ticker (último status):")
    print(last[["ticker","final_status","final_stage","final_attempts","final_info"]].to_string(index=False))

    print("\nContagem por final_status:")
    print(last["final_status"].value_counts().to_string())

    print("\nContagem por final_stage:")
    print(last["final_stage"].value_counts().to_string())

    # detalhado completo (pode ser grande, mas útil)
    print("\nDetalhado (todas tentativas):")
    cols = ["ts","ticker","stage","attempt","result","info"]
    print(df_fail_detail[cols].to_string(index=False))


# =========================
# SQLITE HELPERS
# =========================
def connect_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def _table_cols(conn: sqlite3.Connection, table: str) -> List[str]:
    rows = conn.execute(f"PRAGMA table_info({table});").fetchall()
    return [r[1] for r in rows]

def init_db_and_migrate(conn: sqlite3.Connection) -> None:
    conn.execute("""
    CREATE TABLE IF NOT EXISTS prices (
        ticker TEXT NOT NULL,
        date   TEXT NOT NULL,
        open   REAL,
        high   REAL,
        low    REAL,
        close  REAL,
        adj_close REAL,
        volume REAL,
        PRIMARY KEY (ticker, date)
    );
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS context (
        name  TEXT NOT NULL,
        date  TEXT NOT NULL,
        value REAL,
        PRIMARY KEY (name, date)
    );
    """)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS meta (
        key   TEXT PRIMARY KEY,
        value TEXT
    );
    """)
    conn.commit()

    # migração se a tabela prices era antiga
    cols = set(_table_cols(conn, "prices"))
    for c in ["open","high","low","close","adj_close","volume"]:
        if c not in cols:
            conn.execute(f"ALTER TABLE prices ADD COLUMN {c} REAL;")
    conn.commit()

def upsert_prices(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0

    for c in ["open","high","low","close","adj_close","volume"]:
        if c not in df.columns:
            df[c] = np.nan

    rows = df[["ticker","date","open","high","low","close","adj_close","volume"]].values.tolist()

    conn.executemany("""
    INSERT INTO prices (ticker, date, open, high, low, close, adj_close, volume)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(ticker, date) DO UPDATE SET
        open=excluded.open,
        high=excluded.high,
        low=excluded.low,
        close=excluded.close,
        adj_close=excluded.adj_close,
        volume=excluded.volume;
    """, rows)

    conn.commit()
    return len(rows)

def upsert_context(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    rows = df[["name","date","value"]].values.tolist()
    conn.executemany("""
    INSERT INTO context (name, date, value)
    VALUES (?, ?, ?)
    ON CONFLICT(name, date) DO UPDATE SET
        value=excluded.value;
    """, rows)
    conn.commit()
    return len(rows)


# =========================
# DOWNLOAD HELPERS
# =========================
def _pick_close_series(raw: pd.DataFrame) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(dtype=float)

    cols = list(raw.columns)
    if "Close" in cols:
        s = raw["Close"]
    elif "Adj Close" in cols:
        s = raw["Adj Close"]
    else:
        numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(raw[c])]
        if not numeric_cols:
            return pd.Series(dtype=float)
        s = raw[numeric_cols[0]]

    s = pd.to_numeric(s, errors="coerce").astype(float).dropna()
    return s

def _normalize_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy().reset_index()
    if "Date" in out.columns:
        out.rename(columns={"Date": "date"}, inplace=True)
    elif "Datetime" in out.columns:
        out.rename(columns={"Datetime": "date"}, inplace=True)
    else:
        out.rename(columns={out.columns[0]: "date"}, inplace=True)

    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    out.rename(columns=rename_map, inplace=True)

    for c in ["open","high","low","close","adj_close","volume"]:
        if c not in out.columns:
            out[c] = np.nan

    out["ticker"] = ticker
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")

    out = out[["ticker","date","open","high","low","close","adj_close","volume"]]
    out = out.dropna(subset=["close","adj_close"], how="all")
    return out

def _yf_download_silent(*args, **kwargs):
    # silencia prints internos do yfinance
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return yf.download(*args, **kwargs)

def _ticker_history_silent(ticker: str, start: str, end: str):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)

def _download_batch_yahoo(tickers: List[str], start: str, end: str) -> Tuple[pd.DataFrame, List[str]]:
    if not tickers:
        return pd.DataFrame(), []

    raw = _yf_download_silent(
        tickers=tickers,
        start=start,
        end=end,
        progress=False,
        group_by="ticker",
        auto_adjust=False,
        threads=True
    )

    if raw is None or raw.empty:
        return pd.DataFrame(), tickers[:]

    frames = []
    missing = []

    # 1 ticker (colunas simples)
    if isinstance(raw.columns, pd.Index) and (("Close" in raw.columns) or ("Adj Close" in raw.columns)):
        t = tickers[0]
        df1 = _normalize_ohlcv(raw, t)
        if df1.empty:
            missing.append(t)
        else:
            frames.append(df1)
        return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing

    # multiindex
    for t in tickers:
        try:
            if t not in raw.columns.get_level_values(0):
                missing.append(t)
                continue
            sub = raw[t].copy()
            df_t = _normalize_ohlcv(sub, t)
            if df_t.empty:
                missing.append(t)
            else:
                frames.append(df_t)
        except Exception:
            missing.append(t)

    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return all_df, missing

def _download_single_yahoo_with_fallback(ticker: str, start: str, end: str,
                                        fail_log: List[dict]) -> pd.DataFrame:
    """
    Tenta:
    1) yf.download (SINGLE_DOWNLOAD)
    2) yf.Ticker().history (SINGLE_HISTORY)
    Com retries/backoff e log detalhado em fail_log.
    """
    attempts = 0
    last_info = ""
    last_stage = ""

    for attempt in range(1, SINGLE_RETRIES + 1):
        attempts += 1
        # ---------- stage 1: yf.download ----------
        try:
            raw = _yf_download_silent(
                tickers=ticker, start=start, end=end,
                progress=False, auto_adjust=False, threads=False
            )
            df = _normalize_ohlcv(raw, ticker)
            if df is not None and not df.empty:
                return df
            last_stage = "SINGLE_DOWNLOAD"
            last_info = "EMPTY"
            fail_log.append({
                "ts": pd.Timestamp.utcnow().isoformat(),
                "ticker": ticker,
                "stage": "SINGLE_DOWNLOAD",
                "attempt": attempt,
                "result": "EMPTY",
                "info": ""
            })
        except Exception as e:
            last_stage = "SINGLE_DOWNLOAD"
            last_info = _short_err(e)
            fail_log.append({
                "ts": pd.Timestamp.utcnow().isoformat(),
                "ticker": ticker,
                "stage": "SINGLE_DOWNLOAD",
                "attempt": attempt,
                "result": "EXC",
                "info": last_info
            })

        time.sleep(SINGLE_BACKOFF_BASE * attempt)

        # ---------- stage 2: Ticker().history ----------
        try:
            hist = _ticker_history_silent(ticker, start, end)
            df2 = _normalize_ohlcv(hist, ticker)
            if df2 is not None and not df2.empty:
                return df2
            last_stage = "SINGLE_HISTORY"
            last_info = "EMPTY"
            fail_log.append({
                "ts": pd.Timestamp.utcnow().isoformat(),
                "ticker": ticker,
                "stage": "SINGLE_HISTORY",
                "attempt": attempt,
                "result": "EMPTY",
                "info": ""
            })
        except Exception as e:
            last_stage = "SINGLE_HISTORY"
            last_info = _short_err(e)
            fail_log.append({
                "ts": pd.Timestamp.utcnow().isoformat(),
                "ticker": ticker,
                "stage": "SINGLE_HISTORY",
                "attempt": attempt,
                "result": "EXC",
                "info": last_info
            })

        time.sleep(SINGLE_BACKOFF_BASE * attempt)

    # se chegou aqui, falhou tudo
    fail_log.append({
        "ts": pd.Timestamp.utcnow().isoformat(),
        "ticker": ticker,
        "stage": last_stage if last_stage else "SINGLE",
        "attempt": attempts,
        "result": "FAIL",
        "info": last_info
    })
    return pd.DataFrame()

def download_prices_robust(tickers: List[str], start: str, end: str,
                           batch_size: int, sleep_s: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Retorna:
    - df_ok: preços
    - df_fail_simple: ticker/status (compatível com seu print atual)
    - df_fail_detail: log detalhado pra console
    """
    ok_frames = []
    fails_simple = []
    fail_log = []  # detalhado

    n = len(tickers)
    for i in range(0, n, batch_size):
        batch = tickers[i:i+batch_size]

        # BULK
        try:
            df_batch, missing = _download_batch_yahoo(batch, start, end)
        except Exception as e:
            # se o bulk der ruim total, marca todos como missing e registra
            df_batch = pd.DataFrame()
            missing = batch[:]
            for t in batch:
                fail_log.append({
                    "ts": pd.Timestamp.utcnow().isoformat(),
                    "ticker": t,
                    "stage": "BULK",
                    "attempt": 1,
                    "result": "EXC",
                    "info": _short_err(e)
                })

        if df_batch is not None and not df_batch.empty:
            ok_frames.append(df_batch)

        # fallback individual pros missing
        for t in missing:
            df1 = _download_single_yahoo_with_fallback(t, start, end, fail_log)
            if df1 is None or df1.empty:
                fails_simple.append((t, "falha_download:empty"))
            else:
                ok_frames.append(df1)

        time.sleep(sleep_s)

    df_ok = pd.concat(ok_frames, ignore_index=True) if ok_frames else pd.DataFrame()
    df_fail_simple = pd.DataFrame(fails_simple, columns=["ticker", "status"]) if fails_simple else pd.DataFrame(columns=["ticker","status"])
    df_fail_detail = pd.DataFrame(fail_log) if fail_log else pd.DataFrame(columns=["ts","ticker","stage","attempt","result","info"])

    # agrega status final por ticker no detalhado (para relatório)
    if not df_fail_detail.empty:
        last = df_fail_detail.sort_values(["ticker","ts"]).groupby("ticker").tail(1).copy()
        # cria colunas "final_*" e mescla de volta pra facilitar prints
        finals = last[["ticker","stage","attempt","result","info"]].rename(columns={
            "stage":"final_stage",
            "attempt":"final_attempts",
            "result":"final_status",
            "info":"final_info"
        })
        df_fail_detail = df_fail_detail.merge(finals, on="ticker", how="left")

    return df_ok, df_fail_simple, df_fail_detail

def download_context(context_map: Dict[str, str], start: str, end: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ok_frames = []
    fails = []

    for name, tk in context_map.items():
        try:
            raw = _yf_download_silent(tickers=tk, start=start, end=end, progress=False, auto_adjust=False, threads=False)
            s = _pick_close_series(raw)
            if s.empty:
                fails.append((name, tk, "falha_download:empty_or_no_close"))
                continue

            df = s.to_frame("value").reset_index()
            if "Date" in df.columns:
                df.rename(columns={"Date":"date"}, inplace=True)
            elif "Datetime" in df.columns:
                df.rename(columns={"Datetime":"date"}, inplace=True)
            else:
                df.rename(columns={df.columns[0]:"date"}, inplace=True)

            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["name"] = name
            df = df[["name","date","value"]].dropna(subset=["value"])
            ok_frames.append(df)
        except Exception as e:
            fails.append((name, tk, f"falha_download:{_short_err(e)}"))

    df_ok = pd.concat(ok_frames, ignore_index=True) if ok_frames else pd.DataFrame(columns=["name","date","value"])
    df_fail = pd.DataFrame(fails, columns=["name","ticker","status"]) if fails else pd.DataFrame(columns=["name","ticker","status"])
    return df_ok, df_fail


# =========================
# MAIN
# =========================
def main():
    print("==== BUILD DB (Yahoo Finance / yfinance) ====")
    print(f"DB: {DB_PATH}")
    print(f"Período: {START} -> {END}")
    print(f"Tickers: {len(TOP50_BR)} | Batch: {BATCH_SIZE}")

    conn = connect_db(DB_PATH)
    init_db_and_migrate(conn)

    # Contexto
    print("\nBaixando contexto externo (Yahoo)...")
    ctx_ok, ctx_fail = download_context(CONTEXT_TICKERS, START, END)

    if not ctx_ok.empty:
        nctx = upsert_context(conn, ctx_ok)
        print(f"- contexto OK: {nctx} linhas")
    else:
        print("- contexto OK: 0 linhas")

    if not ctx_fail.empty:
        print("- contexto falhas:")
        print(ctx_fail.head(20).to_string(index=False))

    # Preços
    print("\nBaixando preços Yahoo em lotes...")
    df_ok, df_fail_simple, df_fail_detail = download_prices_robust(
        tickers=TOP50_BR,
        start=START,
        end=END,
        batch_size=BATCH_SIZE,
        sleep_s=SLEEP_BETWEEN_BATCHES
    )

    if not df_ok.empty:
        nins = upsert_prices(conn, df_ok)
        print(f"- preços OK: {df_ok['ticker'].nunique()}/{len(TOP50_BR)} tickers | {nins} linhas upsert")
    else:
        print("- preços OK: 0 linhas")

    if not df_fail_simple.empty:
        print("\n===== DIAGNÓSTICO FALTANTES (simples) =====")
        print(f"Faltantes: {df_fail_simple['ticker'].nunique()}")
        print(df_fail_simple.head(50).to_string(index=False))

    # >>> RELATÓRIO DETALHADO NO CONSOLE <<<
    # (mostra etapas e tentativas)
    print_fail_report(df_fail_detail)

    # meta
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", ("last_update", pd.Timestamp.utcnow().isoformat()))
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", ("start", START))
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", ("end", END))
    conn.commit()
    conn.close()

    print("\nPronto. DB atualizado.")

if __name__ == "__main__":
    main()