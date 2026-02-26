import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.stats.diagnostic import het_arch
from statsmodels.stats.diagnostic import acorr_ljungbox

from arch import arch_model


RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"

OUT_COMP_CSV = "garch_model_comparison.csv"
OUT_BEST_VOL_CSV = "best_model_conditional_volatility.csv"
OUT_BEST_SUMMARY_TXT = "best_garch_model_summary.txt"

PLOT_VOL_FULL = "plot_best_cond_vol_full.png"
PLOT_VOL_RECENT = "plot_best_cond_vol_recent_2y.png"
PLOT_VOL_COMPARE = "plot_best_cond_vs_realized_30d.png"


def arch_lm_test(x: pd.Series, lags_list=(5, 10, 20)):
    """
    ARCH LM:
      H0: нет ARCH-эффекта (гомоскедастичность)
      H1: есть ARCH-эффект (условная гетероскедастичность)
    """
    x = x.dropna().astype(float)
    out = []
    for L in lags_list:
        lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(x, nlags=L)
        out.append({
            "lags": L,
            "LM_stat": float(lm_stat),
            "LM_pvalue": float(lm_pvalue),
            "F_stat": float(f_stat),
            "F_pvalue": float(f_pvalue),
        })
    return pd.DataFrame(out)


def ljung_box_pvalues(x: pd.Series, lags=(10, 20, 30)):
    df = acorr_ljungbox(x.dropna(), lags=list(lags), return_df=True)
    # вернём как словарь lag -> pvalue
    return {int(l): float(df.loc[l, "lb_pvalue"]) for l in df.index}


def compute_persistence(model_name: str, params: dict):
    """
    Приближённая персистентность:
      - GARCH(1,1): alpha1 + beta1
      - GJR-GARCH(1,1): alpha1 + 0.5*gamma1 + beta1 (прибл. при симметр. инновациях)
      - EGARCH(1,1): beta1 (в лог-дисперсии)
    """
    if model_name.startswith("GARCH"):
        a = params.get("alpha[1]", np.nan)
        b = params.get("beta[1]", np.nan)
        return float(a + b)
    if model_name.startswith("GJR"):
        a = params.get("alpha[1]", np.nan)
        g = params.get("gamma[1]", np.nan)
        b = params.get("beta[1]", np.nan)
        return float(a + 0.5 * g + b)
    if model_name.startswith("EGARCH"):
        b = params.get("beta[1]", np.nan)
        return float(b)
    return np.nan


def half_life(persistence: float):
    if persistence is None or np.isnan(persistence):
        return np.nan
    if persistence <= 0 or persistence >= 1:
        return np.nan
    return float(np.log(0.5) / np.log(persistence))


def fit_one_model(y_pct: pd.Series, vol: str, p: int, o: int, q: int, dist: str, model_label: str):
    """
    y_pct: доходности в процентах (умножили на 100)
    """
    am = arch_model(
        y_pct,
        mean="Constant",
        vol=vol,
        p=p,
        o=o,
        q=q,
        dist=dist,
        rescale=False
    )
    res = am.fit(disp="off")
    params = res.params.to_dict()

    std_resid = pd.Series(res.std_resid, index=y_pct.index).dropna()
    lb_resid = ljung_box_pvalues(std_resid, lags=(10, 20, 30))
    lb_sq = ljung_box_pvalues(std_resid**2, lags=(10, 20, 30))

    # ARCH LM уже на стандартизованных остатках (хотим, чтобы ARCH-эффект исчез)
    arch_df = arch_lm_test(std_resid, lags_list=(5, 10, 20))
    arch_p_10 = float(arch_df.loc[arch_df["lags"] == 10, "LM_pvalue"].iloc[0])

    pers = compute_persistence(model_label, params)
    hl = half_life(pers)

    row = {
        "model": model_label,
        "dist": dist,
        "aic": float(res.aic),
        "bic": float(res.bic),
        "loglik": float(res.loglikelihood),
        "persistence": pers,
        "half_life_days": hl,
        "LB_resid_p10": lb_resid[10],
        "LB_resid_p20": lb_resid[20],
        "LB_resid_p30": lb_resid[30],
        "LB_sq_p10": lb_sq[10],
        "LB_sq_p20": lb_sq[20],
        "LB_sq_p30": lb_sq[30],
        "ARCH_LM_p10_on_std_resid": arch_p_10,
    }

    # Добавим основные параметры (не все, а ключевые)
    for k in ["mu", "omega", "alpha[1]", "beta[1]", "gamma[1]", "nu"]:
        if k in params:
            row[k] = float(params[k])

    return res, row


def main():
    y = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True).iloc[:, 0].dropna().astype(float)
    y.name = "BTC_log_return"

    # ARCH LM на самих доходностях (должно быть сильно значимо)
    arch_raw = arch_lm_test(y, lags_list=(5, 10, 20))

    # Для устойчивости оптимизации переводим в проценты
    y_pct = (y * 100.0).dropna()

    specs = [
        # label, vol, p, o, q
        ("GARCH(1,1)", "GARCH", 1, 0, 1),
        ("GJR(1,1)", "GARCH", 1, 1, 1),      # GJR/TGARCH
        ("EGARCH(1,1)", "EGARCH", 1, 1, 1),
    ]
    dists = ["normal", "t"]

    results = []
    fitted = {}

    for label, vol, p, o, q in specs:
        for dist in dists:
            try:
                res, row = fit_one_model(y_pct, vol, p, o, q, dist, label)
                results.append(row)
                fitted[(label, dist)] = res
            except Exception as e:
                results.append({
                    "model": label,
                    "dist": dist,
                    "aic": np.nan,
                    "bic": np.nan,
                    "loglik": np.nan,
                    "error": str(e)[:200],
                })

    comp = pd.DataFrame(results)
    comp.to_csv(OUT_COMP_CSV, index=False)

    comp_ok = comp.dropna(subset=["bic"]).sort_values("bic")
    if comp_ok.empty:
        raise RuntimeError("Не удалось оценить ни одной GARCH-модели. Пришли файл garch_model_comparison.csv и ошибку.")

    best = comp_ok.iloc[0]
    best_key = (best["model"], best["dist"])
    best_res = fitted[best_key]

    # Условная волатильность в процентах -> обратно в доли
    cond_vol_daily = pd.Series(best_res.conditional_volatility, index=y_pct.index) / 100.0
    cond_vol_ann_365 = cond_vol_daily * np.sqrt(365)

    out_vol = pd.DataFrame({
        "return": y.loc[cond_vol_daily.index],
        "cond_vol_daily": cond_vol_daily,
        "cond_vol_annualized_365": cond_vol_ann_365,
    }).dropna()
    out_vol.to_csv(OUT_BEST_VOL_CSV, index=True)

    # summary в текст
    with open(OUT_BEST_SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("ARCH LM test on raw returns (want small p-values => ARCH effect exists):\n")
        f.write(arch_raw.to_string(index=False))
        f.write("\n\nBest model by BIC:\n")
        f.write(f"model={best['model']}, dist={best['dist']}\n")
        f.write("\nModel comparison (sorted by BIC):\n")
        f.write(comp_ok.to_string(index=False))
        f.write("\n\nBest model full summary:\n")
        f.write(best_res.summary().as_text())

    # --- ПЛОТ 1: условная волатильность (annualized) весь период ---
    plt.figure()
    plt.plot(out_vol.index, out_vol["cond_vol_annualized_365"])
    plt.title(f"Best conditional volatility (annualized sqrt(365)) | {best['model']} | dist={best['dist']}")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.tight_layout()
    plt.savefig(PLOT_VOL_FULL, dpi=200)
    plt.close()

    # --- ПЛОТ 2: последние 2 года ---
    last_date = out_vol.index.max()
    cutoff = last_date - pd.Timedelta(days=365 * 2)
    recent = out_vol.loc[out_vol.index >= cutoff]

    plt.figure()
    plt.plot(recent.index, recent["cond_vol_annualized_365"])
    plt.title(f"Best conditional volatility (last 2y) | {best['model']} | dist={best['dist']}")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.tight_layout()
    plt.savefig(PLOT_VOL_RECENT, dpi=200)
    plt.close()

    # --- ПЛОТ 3: сравнение с realized 30d (annualized sqrt(365)) ---
    realized_30d = y.rolling(30).std(ddof=1) * np.sqrt(365)
    compare = pd.DataFrame({
        "cond_vol_ann_365": out_vol["cond_vol_annualized_365"],
        "realized_30d_ann_365": realized_30d
    }).dropna()

    plt.figure()
    plt.plot(compare.index, compare["cond_vol_ann_365"], label="Conditional vol (GARCH)")
    plt.plot(compare.index, compare["realized_30d_ann_365"], label="Realized vol 30d")
    plt.title("Conditional vs realized volatility (annualized sqrt(365))")
    plt.xlabel("Date")
    plt.ylabel("Annualized volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_VOL_COMPARE, dpi=200)
    plt.close()

    # --- Печать в консоль ---
    print("OK - Step 5/6 completed")
    print(f"Saved comparison: {OUT_COMP_CSV}")
    print(f"Saved best vol series: {OUT_BEST_VOL_CSV}")
    print(f"Saved best summary: {OUT_BEST_SUMMARY_TXT}")
    print(f"Saved plots: {PLOT_VOL_FULL}, {PLOT_VOL_RECENT}, {PLOT_VOL_COMPARE}")

    print("\nARCH LM on raw returns (want p < 0.05):")
    print(arch_raw)

    print("\nTop models by BIC:")
    show_cols = [c for c in ["model", "dist", "bic", "aic", "persistence", "half_life_days",
                            "LB_sq_p20", "ARCH_LM_p10_on_std_resid"] if c in comp_ok.columns]
    print(comp_ok[show_cols].head(6))

    print(f"\nBest by BIC: model={best['model']}, dist={best['dist']}")
    print(f"Persistence ≈ {best.get('persistence', np.nan)} | Half-life(days) ≈ {best.get('half_life_days', np.nan)}")


if __name__ == "__main__":
    main()