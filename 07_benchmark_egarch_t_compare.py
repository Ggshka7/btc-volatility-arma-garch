import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model

RETURNS_MIN_CSV = "log_returns_BTC_SP500_GOLD_daily_2014-09-01_to_today.csv"

OUT_VOL_CSV = "cond_vol_EGARCHt_BTC_SP500_GOLD_annualized252.csv"
OUT_SUMMARY_CSV = "cond_vol_EGARCHt_summary.csv"
PLOT_VOL = "plot_cond_vol_EGARCHt_annualized252.png"


def fit_egarch_t(r: pd.Series):
    # arch стабильнее на процентах
    y = (r.dropna().astype(float) * 100.0)
    am = arch_model(
        y,
        mean="Constant",
        vol="EGARCH",
        p=1, o=1, q=1,
        dist="t",
        rescale=False
    )
    res = am.fit(disp="off")
    # conditional volatility в процентах -> обратно в доли
    sigma_daily = pd.Series(res.conditional_volatility, index=y.index) / 100.0
    return res, sigma_daily


def main():
    ret = pd.read_csv(RETURNS_MIN_CSV, index_col=0, parse_dates=True).dropna()
    # annualize для сопоставления с рынками акций/золота на торговых днях
    SCALE = 252

    vols = {}
    summaries = []

    for col in ["BTC", "SP500", "GOLD"]:
        res, sigma_daily = fit_egarch_t(ret[col])
        sigma_ann = sigma_daily * np.sqrt(SCALE)
        vols[col] = sigma_ann

        # базовые метрики
        s = sigma_ann.dropna()
        summaries.append({
            "asset": col,
            "mean": float(s.mean()),
            "median": float(s.median()),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
            "min": float(s.min()),
            "nobs": int(s.shape[0]),
            "nu": float(res.params["nu"]) if "nu" in res.params else np.nan,
            "beta1": float(res.params["beta[1]"]) if "beta[1]" in res.params else np.nan,
            "gamma1": float(res.params["gamma[1]"]) if "gamma[1]" in res.params else np.nan,
        })

    vol_df = pd.DataFrame(vols).dropna()
    vol_df.to_csv(OUT_VOL_CSV, index=True)

    summ_df = pd.DataFrame(summaries)
    summ_df.to_csv(OUT_SUMMARY_CSV, index=False)

    # plot
    plt.figure()
    plt.plot(vol_df.index, vol_df["BTC"], label="BTC")
    plt.plot(vol_df.index, vol_df["SP500"], label="SP500")
    plt.plot(vol_df.index, vol_df["GOLD"], label="GOLD")
    plt.title("Conditional volatility EGARCH(1,1)-t (annualized sqrt(252), intersection dates)")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_VOL, dpi=200)
    plt.close()

    print("OK - Step 8 completed")
    print(f"Saved: {OUT_VOL_CSV}, {OUT_SUMMARY_CSV}, {PLOT_VOL}")
    print("\nSummary (EGARCH-t, annualized sqrt(252)):")
    print(summ_df)


if __name__ == "__main__":
    main()