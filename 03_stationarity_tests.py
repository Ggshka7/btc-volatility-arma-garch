import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import adfuller, kpss

PRICES_CSV = "prices_daily_2014-09-01_to_today.csv"
BTC_RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"

OUT_CSV = "stationarity_tests_BTC.csv"


def run_adf(x: pd.Series, regression: str = "c"):
    """
    ADF:
      H0: unit root (нестационарность)
      H1: стационарность
    regression:
      'c'  -> константа
      'ct' -> константа + тренд
      'n'  -> без константы
    """
    x = x.dropna().astype(float)
    res = adfuller(x, regression=regression, autolag="AIC")
    return {
        "test": "ADF",
        "regression": regression,
        "stat": res[0],
        "pvalue": res[1],
        "usedlag": res[2],
        "nobs": res[3],
        "crit_1%": res[4]["1%"],
        "crit_5%": res[4]["5%"],
        "crit_10%": res[4]["10%"],
    }


def run_kpss(x: pd.Series, regression: str = "c"):
    """
    KPSS:
      H0: стационарность (уровневая при 'c', тренд-стационарность при 'ct')
      H1: unit root (нестационарность)
    """
    x = x.dropna().astype(float)
    stat, pvalue, lags, crit = kpss(x, regression=regression, nlags="auto")
    return {
        "test": "KPSS",
        "regression": regression,
        "stat": stat,
        "pvalue": pvalue,
        "usedlag": lags,
        "nobs": len(x),
        "crit_1%": crit["1%"],
        "crit_5%": crit["5%"],
        "crit_10%": crit["10%"],
    }


def main():
    prices = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
    if "BTC" not in prices.columns:
        raise RuntimeError(f"В {PRICES_CSV} нет колонки BTC. Колонки: {list(prices.columns)}")

    btc_price = prices["BTC"].dropna()
    btc_log_price = np.log(btc_price)

    btc_ret = pd.read_csv(BTC_RETURNS_CSV, index_col=0, parse_dates=True).iloc[:, 0].dropna()
    btc_ret.name = "BTC_log_return"

    results = []

    # 1) Цены (лог-цены) — обычно НЕ стационарны
    results.append({"series": "log(BTC price)", **run_adf(btc_log_price, regression="c")})
    results.append({"series": "log(BTC price)", **run_adf(btc_log_price, regression="ct")})
    results.append({"series": "log(BTC price)", **run_kpss(btc_log_price, regression="c")})
    results.append({"series": "log(BTC price)", **run_kpss(btc_log_price, regression="ct")})

    # 2) Доходности — обычно стационарны
    results.append({"series": "BTC log-returns", **run_adf(btc_ret, regression="c")})
    results.append({"series": "BTC log-returns", **run_kpss(btc_ret, regression="c")})

    out = pd.DataFrame(results)
    out.to_csv(OUT_CSV, index=False)

    print("OK - Step 3 completed")
    print(f"Saved: {OUT_CSV}")
    print("\nStationarity tests (BTC):")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print(out[["series", "test", "regression", "stat", "pvalue", "usedlag", "nobs", "crit_5%"]])


if __name__ == "__main__":
    main()