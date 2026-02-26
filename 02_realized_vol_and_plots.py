import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Входные файлы (у тебя они уже созданы предыдущим шагом)
PRICES_CSV = "prices_daily_2014-09-01_to_today.csv"
BTC_RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"
RETURNS_MIN_CSV = "log_returns_BTC_SP500_GOLD_daily_2014-09-01_to_today.csv"

# Выходные файлы
OUT_OVERVIEW_CSV = "vol_overview_metrics.csv"
OUT_YEARLY_CSV = "vol_by_year.csv"
OUT_XLSX = "vol_outputs.xlsx"

PLOT_BTC_PRICE = "plot_btc_price.png"
PLOT_ROLLING_VOL = "plot_rolling_vol_30d.png"
PLOT_YEARLY_VOL = "plot_yearly_vol.png"


def annualized_vol(r: pd.Series, scale: int) -> float:
    """Годовая волатильность: std(daily_returns) * sqrt(scale)"""
    return float(r.std(ddof=1) * np.sqrt(scale))


def rolling_annualized_vol(r: pd.Series, window: int, scale: int) -> pd.Series:
    """Скользящая годовая волатильность: rolling std * sqrt(scale)"""
    return r.rolling(window=window).std(ddof=1) * np.sqrt(scale)


def realized_vol_by_year(r: pd.Series, scale: int) -> pd.Series:
    """Годовая realized vol по годам (annualized)."""
    df = pd.DataFrame({"r": r}).dropna()
    df["year"] = df.index.year
    return df.groupby("year")["r"].std(ddof=1) * np.sqrt(scale)


def main():
    # --- 1) Читаем данные ---
    prices = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
    btc_ret_full = pd.read_csv(BTC_RETURNS_CSV, index_col=0, parse_dates=True).iloc[:, 0]
    ret_min = pd.read_csv(RETURNS_MIN_CSV, index_col=0, parse_dates=True)

    # Убедимся, что имена колонок ожидаемые
    # ret_min: BTC, SP500, GOLD
    expected_cols = {"BTC", "SP500", "GOLD"}
    if set(ret_min.columns) != expected_cols:
        # Если порядок/названия отличаются — попробуем привести
        ret_min.columns = [c.strip() for c in ret_min.columns]
    if not expected_cols.issubset(set(ret_min.columns)):
        raise RuntimeError(f"В {RETURNS_MIN_CSV} ожидались колонки BTC, SP500, GOLD. Сейчас: {list(ret_min.columns)}")

    btc_ret_trading = ret_min["BTC"].dropna()
    sp500_ret = ret_min["SP500"].dropna()
    gold_ret = ret_min["GOLD"].dropna()

    # --- 2) Метрики волатильности (две шкалы annualization) ---
    # Для BTC в полном календаре логично sqrt(365)
    # Для сравнения BTC vs SP500 vs GOLD на пересечении дат используем sqrt(252)
    vol_btc_full_365 = annualized_vol(btc_ret_full, 365)
    vol_btc_full_252 = annualized_vol(btc_ret_full, 252)

    vol_btc_trading_252 = annualized_vol(btc_ret_trading, 252)
    vol_sp500_252 = annualized_vol(sp500_ret, 252)
    vol_gold_252 = annualized_vol(gold_ret, 252)

    overview = pd.DataFrame(
        [
            ["BTC (full calendar)", "2014-09-01+", "sqrt(365)", vol_btc_full_365],
            ["BTC (full calendar)", "2014-09-01+", "sqrt(252)", vol_btc_full_252],
            ["BTC (intersection dates)", "intersection BTC/SP500/GOLD", "sqrt(252)", vol_btc_trading_252],
            ["S&P500 (intersection dates)", "intersection BTC/SP500/GOLD", "sqrt(252)", vol_sp500_252],
            ["GOLD (intersection dates)", "intersection BTC/SP500/GOLD", "sqrt(252)", vol_gold_252],
        ],
        columns=["Series", "Sample", "Annualization", "AnnualizedVol"]
    )

    overview.to_csv(OUT_OVERVIEW_CSV, index=False)

    # --- 3) Годовая realized vol по годам (для сравнения на одинаковых датах) ---
    yearly_btc = realized_vol_by_year(btc_ret_trading, 252).rename("BTC")
    yearly_sp500 = realized_vol_by_year(sp500_ret, 252).rename("SP500")
    yearly_gold = realized_vol_by_year(gold_ret, 252).rename("GOLD")

    yearly = pd.concat([yearly_btc, yearly_sp500, yearly_gold], axis=1).dropna()
    yearly.index.name = "Year"
    yearly.to_csv(OUT_YEARLY_CSV, index=True)

    # --- 4) Rolling volatility (30 дней) ---
    window = 30
    roll = pd.DataFrame({
        "BTC": rolling_annualized_vol(btc_ret_trading, window, 252),
        "SP500": rolling_annualized_vol(sp500_ret, window, 252),
        "GOLD": rolling_annualized_vol(gold_ret, window, 252),
    }).dropna()

    # --- 5) Сохраняем в Excel одним файлом ---
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="overview", index=False)
        yearly.to_excel(writer, sheet_name="vol_by_year", index=True)
        # rolling — большой, но полезен для графиков/проверок
        roll.to_excel(writer, sheet_name="rolling_vol_30d", index=True)

    # --- 6) Графики ---
    # 6.1 BTC price (лог-шкала)
    if "BTC" in prices.columns:
        btc_price = prices["BTC"].dropna()
        plt.figure()
        plt.plot(btc_price.index, btc_price.values)
        plt.yscale("log")
        plt.title("BTC price (log scale)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.tight_layout()
        plt.savefig(PLOT_BTC_PRICE, dpi=200)
        plt.close()

    # 6.2 Rolling vol 30d (annualized, sqrt(252), intersection dates)
    plt.figure()
    plt.plot(roll.index, roll["BTC"], label="BTC")
    plt.plot(roll.index, roll["SP500"], label="SP500")
    plt.plot(roll.index, roll["GOLD"], label="GOLD")
    plt.title("Rolling 30-day annualized volatility (sqrt(252), intersection dates)")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_ROLLING_VOL, dpi=200)
    plt.close()

    # 6.3 Yearly realized vol
    plt.figure()
    plt.plot(yearly.index, yearly["BTC"], marker="o", label="BTC")
    plt.plot(yearly.index, yearly["SP500"], marker="o", label="SP500")
    plt.plot(yearly.index, yearly["GOLD"], marker="o", label="GOLD")
    plt.title("Yearly realized volatility (annualized, sqrt(252), intersection dates)")
    plt.xlabel("Year")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_YEARLY_VOL, dpi=200)
    plt.close()

    # --- 7) Печать итогов в консоль ---
    print("OK - Step 2 completed")
    print(f"Saved: {OUT_OVERVIEW_CSV}, {OUT_YEARLY_CSV}, {OUT_XLSX}")
    print(f"Saved plots: {PLOT_BTC_PRICE}, {PLOT_ROLLING_VOL}, {PLOT_YEARLY_VOL}")
    print("\nOverview metrics:")
    print(overview)


if __name__ == "__main__":
    main()