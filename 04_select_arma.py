import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

BTC_RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"

OUT_GRID_CSV = "arma_grid_results.csv"
OUT_BEST_SUMMARY_TXT = "arma_best_summary.txt"
OUT_BEST_FITTED_CSV = "arma_best_fitted_and_residuals.csv"


def fit_arma(y: pd.Series, p: int, q: int):
    # ARMA(p,q) = ARIMA(p,0,q)
    model = ARIMA(
        y,
        order=(p, 0, q),
        trend="c",  # константа (средняя доходность)
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    res = model.fit()
    return res


def main():
    warnings.filterwarnings("ignore")

    y = pd.read_csv(BTC_RETURNS_CSV, index_col=0, parse_dates=True).iloc[:, 0].dropna().astype(float)
    y.name = "BTC_log_return"

    max_p = 3
    max_q = 3

    rows = []
    best_bic = None
    best_res = None
    best_order = None

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                res = fit_arma(y, p, q)
                aic = float(res.aic)
                bic = float(res.bic)
                llf = float(res.llf)

                rows.append({
                    "p": p,
                    "q": q,
                    "aic": aic,
                    "bic": bic,
                    "llf": llf,
                    "nobs": int(res.nobs),
                })

                if (best_bic is None) or (bic < best_bic):
                    best_bic = bic
                    best_res = res
                    best_order = (p, q)

            except Exception as e:
                rows.append({
                    "p": p,
                    "q": q,
                    "aic": np.nan,
                    "bic": np.nan,
                    "llf": np.nan,
                    "nobs": len(y),
                    "error": str(e)[:200],
                })

    grid = pd.DataFrame(rows)
    grid.to_csv(OUT_GRID_CSV, index=False)

    if best_res is None:
        raise RuntimeError("Не удалось оценить ни одной ARMA-модели. Уменьши max_p/max_q или пришли ошибку.")

    p_best, q_best = best_order

    # Диагностика автокорреляции остатков (Ljung-Box)
    resid = pd.Series(best_res.resid, index=y.index).dropna()
    lb_10 = acorr_ljungbox(resid, lags=[10], return_df=True)
    lb_20 = acorr_ljungbox(resid, lags=[20], return_df=True)
    lb_30 = acorr_ljungbox(resid, lags=[30], return_df=True)

    # Сохраним fitted + residuals
    fitted = pd.Series(best_res.fittedvalues, index=y.index).rename("fitted").dropna()
    out_fit = pd.concat([y.rename("y"), fitted, resid.rename("resid")], axis=1).dropna()
    out_fit.to_csv(OUT_BEST_FITTED_CSV, index=True)

    # Сохраним summary в txt
    with open(OUT_BEST_SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write(f"Best ARMA by BIC: (p,q)=({p_best},{q_best})\n\n")
        f.write(best_res.summary().as_text())
        f.write("\n\nLjung-Box on residuals:\n")
        f.write(f"LB(10) p-value = {float(lb_10['lb_pvalue'].iloc[0]):.6f}\n")
        f.write(f"LB(20) p-value = {float(lb_20['lb_pvalue'].iloc[0]):.6f}\n")
        f.write(f"LB(30) p-value = {float(lb_30['lb_pvalue'].iloc[0]):.6f}\n")

    # Печать ключевого в консоль
    print("OK - Step 4 completed")
    print(f"Saved grid: {OUT_GRID_CSV}")
    print(f"Saved best summary: {OUT_BEST_SUMMARY_TXT}")
    print(f"Saved fitted/residuals: {OUT_BEST_FITTED_CSV}")

    grid_ok = grid.dropna(subset=["bic"]).sort_values("bic").head(10)
    print("\nTop-10 models by BIC:")
    print(grid_ok[["p", "q", "aic", "bic", "llf"]])

    print(f"\nBest by BIC: ARMA({p_best},{q_best})")
    print("Ljung-Box p-values on residuals (want > 0.05):")
    print(f"LB(10) p = {float(lb_10['lb_pvalue'].iloc[0]):.6f}")
    print(f"LB(20) p = {float(lb_20['lb_pvalue'].iloc[0]):.6f}")
    print(f"LB(30) p = {float(lb_30['lb_pvalue'].iloc[0]):.6f}")


if __name__ == "__main__":
    main()