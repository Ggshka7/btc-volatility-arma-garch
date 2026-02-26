import os
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone
from contextlib import redirect_stdout, redirect_stderr

# Требование: весь анализ с 01.09.2014
START_DATE = "2014-09-01"
END_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

OUT_PRICES_CSV = "prices_daily_2014-09-01_to_today.csv"
OUT_BTC_RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"
OUT_RETURNS_BTC_SP500_GOLD_CSV = "log_returns_BTC_SP500_GOLD_daily_2014-09-01_to_today.csv"
OUT_RETURNS_ALL_COMMON_CSV = "log_returns_ALL_COMMON_daily_2014-09-01_to_today.csv"


def _yf_download_silent(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Скачивание через yfinance без лишних сообщений в консоли."""
    devnull = open(os.devnull, "w")
    try:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            df = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
    finally:
        devnull.close()
    return df


def _ensure_series(x) -> pd.Series:
    """Приводит колонку к Series, даже если внезапно пришёл DataFrame."""
    if isinstance(x, pd.Series):
        return x
    if isinstance(x, pd.DataFrame):
        if x.shape[1] == 0:
            raise RuntimeError("Пустой DataFrame при приведении к Series")
        return x.iloc[:, 0]
    raise RuntimeError(f"Неподдерживаемый тип данных: {type(x)}")


def download_close(ticker: str, start: str, end: str) -> pd.Series:
    df = _yf_download_silent(ticker, start, end)
    if df is None or df.empty:
        raise RuntimeError(f"Не удалось скачать данные для тикера {ticker}")

    # Иногда yfinance может вернуть MultiIndex-колонки — выпрямляем
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    has_adj = "Adj Close" in df.columns
    if has_adj:
        adj = _ensure_series(df["Adj Close"])
        # проверка: есть ли хоть одно ненулевое/не-NaN значение
        if adj.notna().to_numpy().sum() > 0:
            s = adj.copy()
        else:
            s = _ensure_series(df["Close"]).copy()
    else:
        s = _ensure_series(df["Close"]).copy()

    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.name = ticker
    return s


def try_gold_series(start: str, end: str) -> pd.Series:
    # 1) Spot золото (часто падает), 2) фьючерс GC=F, 3) ETF GLD
    for t in ["XAUUSD=X", "GC=F", "GLD"]:
        try:
            return download_close(t, start, end).rename("GOLD")
        except Exception:
            continue
    raise RuntimeError("Не удалось скачать золото ни как XAUUSD=X, ни как GC=F, ни как GLD")


def log_returns_from_prices(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff()


def main():
    btc = download_close("BTC-USD", START_DATE, END_DATE).rename("BTC")
    sp500 = download_close("^GSPC", START_DATE, END_DATE).rename("SP500")
    gold = try_gold_series(START_DATE, END_DATE)  # GOLD
    eth = download_close("ETH-USD", START_DATE, END_DATE).rename("ETH")
    xrp = download_close("XRP-USD", START_DATE, END_DATE).rename("XRP")

    prices = pd.concat([btc, sp500, gold, eth, xrp], axis=1).sort_index()
    prices.to_csv(OUT_PRICES_CSV, index=True)

    # BTC доходности: календарь BTC (24/7)
    btc_prices = prices["BTC"].dropna()
    btc_ret = log_returns_from_prices(btc_prices).dropna()
    btc_ret.to_csv(OUT_BTC_RETURNS_CSV, index=True)

    # Сравнение минимум: пересечение дат BTC/SP500/GOLD
    subset_min = prices[["BTC", "SP500", "GOLD"]].dropna()
    ret_min = subset_min.apply(log_returns_from_prices).dropna()
    ret_min.to_csv(OUT_RETURNS_BTC_SP500_GOLD_CSV, index=True)

    # Расширенное сравнение: пересечение дат для всех 5 активов
    subset_all = prices[["BTC", "SP500", "GOLD", "ETH", "XRP"]].dropna()
    ret_all = subset_all.apply(log_returns_from_prices).dropna()
    ret_all.to_csv(OUT_RETURNS_ALL_COMMON_CSV, index=True)

    print("OK")
    print(f"Период цен: {START_DATE} ... {END_DATE}")
    print(f"Файл цен: {OUT_PRICES_CSV} | строк: {len(prices)}")

    print("\nBTC лог-доходности (01.09.2014+):")
    print(f"{OUT_BTC_RETURNS_CSV} | строк: {len(btc_ret)} | первая дата: {btc_ret.index.min()} | последняя: {btc_ret.index.max()}")

    print("\nBTC+SP500+GOLD лог-доходности (пересечение дат):")
    print(f"{OUT_RETURNS_BTC_SP500_GOLD_CSV} | строк: {len(ret_min)} | первая дата: {ret_min.index.min()} | последняя: {ret_min.index.max()}")

    print("\nBTC+SP500+GOLD+ETH+XRP лог-доходности (пересечение дат):")
    print(f"{OUT_RETURNS_ALL_COMMON_CSV} | строк: {len(ret_all)} | первая дата: {ret_all.index.min()} | последняя: {ret_all.index.max()}")

    print("\nПервые 5 строк BTC доходностей:")
    print(btc_ret.head(5))


if __name__ == "__main__":
    main()