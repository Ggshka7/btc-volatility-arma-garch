import numpy as np
import pandas as pd

COMP_CSV = "garch_model_comparison.csv"
BEST_VOL_CSV = "best_model_conditional_volatility.csv"

OUT_PEAKS_CSV = "btc_cond_vol_peaks_top20.csv"
OUT_SNIPPETS_TXT = "report_snippets_BTC.txt"


def main():
    comp = pd.read_csv(COMP_CSV)
    comp_ok = comp.dropna(subset=["bic"]).sort_values("bic").reset_index(drop=True)
    best = comp_ok.iloc[0].to_dict()

    vol = pd.read_csv(BEST_VOL_CSV, index_col=0, parse_dates=True)

    # Summary stats of conditional vol (annualized sqrt(365) уже внутри файла)
    s = vol["cond_vol_annualized_365"].dropna()
    stats = {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p90": float(s.quantile(0.90)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "min": float(s.min()),
        "start": str(s.index.min().date()),
        "end": str(s.index.max().date()),
        "nobs": int(s.shape[0]),
    }

    # Top volatility days
    peaks = s.sort_values(ascending=False).head(20)
    peaks_df = pd.DataFrame({"date": peaks.index.date, "cond_vol_annualized_365": peaks.values})
    peaks_df.to_csv(OUT_PEAKS_CSV, index=False)

    # Extract parameters if present
    # (в comparison.csv они должны быть колонками: mu, omega, alpha[1], beta[1], gamma[1], nu)
    params = {}
    for k in ["mu", "omega", "alpha[1]", "beta[1]", "gamma[1]", "nu", "persistence", "half_life_days"]:
        if k in best and pd.notna(best[k]):
            params[k] = float(best[k])

    # Prepare ready-to-paste text
    lines = []
    lines.append("Готовые вставки в отчёт (BTC, 01.09.2014–н.в.)\n")

    lines.append("1) Наличие ARCH-эффекта и мотивация GARCH\n"
                 "Тест ARCH LM на лог-доходностях BTC отвергает нулевую гипотезу об отсутствии ARCH-эффекта "
                 "(p-value практически нулевой на лагах 5/10/20). Это подтверждает кластеризацию волатильности "
                 "и необходимость моделирования условной дисперсии через модели семейства GARCH.\n")

    lines.append("2) Выбор модели\n"
                 f"Среди спецификаций GARCH(1,1), GJR-GARCH(1,1) и EGARCH(1,1) с нормальным и t-распределением ошибок "
                 f"лучшая по BIC — {best.get('model')} с распределением ошибок dist={best.get('dist')}. "
                 "Выбор t-распределения экономически оправдан для криптоактивов из-за толстых хвостов (скачки доходностей).\n")

    if "persistence" in params:
        lines.append("3) Персистентность и half-life\n"
                     f"Оценка персистентности волатильности ≈ {params['persistence']:.6f}, что близко к 1 и означает "
                     "очень медленное затухание шоков. "
                     f"Оценочный half-life (время, за которое эффект шока уменьшается вдвое) ≈ {params.get('half_life_days', np.nan):.2f} дней. "
                     "Это отражает режимность и длительное сохранение повышенной неопределённости на крипторынке.\n")

    # Asymmetry term (gamma) interpretation for EGARCH/GJR if available
    if "gamma[1]" in params:
        g = params["gamma[1]"]
        sign_text = ("Отрицательный" if g < 0 else "Положительный")
        lines.append("4) Асимметрия реакции на шоки\n"
                     f"Параметр асимметрии (gamma) = {g:.6f}. {sign_text} знак означает, что шоки разного знака "
                     "по-разному влияют на будущую волатильность (эффект асимметрии/‘leverage’): "
                     "обычно отрицательные доходности увеличивают будущую волатильность сильнее положительных.\n")

    if "nu" in params:
        lines.append("5) Толстые хвосты\n"
                     f"Для t-распределения оценена степень свободы nu ≈ {params['nu']:.3f}. "
                     "Конечное nu подтверждает толстые хвосты распределения доходностей BTC: экстремальные движения "
                     "встречаются чаще, чем предполагает нормальное распределение.\n")

    lines.append("6) Динамика условной волатильности\n"
                 f"Условная годовая волатильность (annualized, sqrt(365)) на выборке {stats['start']}–{stats['end']} "
                 f"имеет среднее ≈ {stats['mean']:.3f}, медиану ≈ {stats['median']:.3f}, "
                 f"95-й перцентиль ≈ {stats['p95']:.3f}, максимум ≈ {stats['max']:.3f}. "
                 "Визуально наблюдаются периоды кластеризации: после крупных шоков волатильность остаётся высокой "
                 "на длительном интервале, что согласуется с гипотезой волатильностных кластеров.\n")

    lines.append("7) Как это связать с особенностями крипторынков\n"
                 "Полученные свойства (высокая персистентность, толстые хвосты, режимные всплески) согласуются с тем, "
                 "что BTC торгуется 24/7, чувствителен к потокам ликвидности и риск-аппетиту, а также подвержен резким "
                 "информационным и регуляторным шокам. Отсутствие единого фундаментального ‘якоря’ и доминирование "
                 "ожиданий/настроений усиливают режимность и экстремальные движения.\n")

    # Print key numbers
    lines.append("\nКлючевые числа (для таблицы в отчёте):\n")
    lines.append(f"- Best model by BIC: {best.get('model')} | dist={best.get('dist')}\n")
    for k, v in params.items():
        lines.append(f"- {k}: {v}\n")

    with open(OUT_SNIPPETS_TXT, "w", encoding="utf-8") as f:
        f.write("".join(lines))

    print("OK - Step 7 completed")
    print(f"Saved: {OUT_PEAKS_CSV}")
    print(f"Saved: {OUT_SNIPPETS_TXT}")
    print("\nBest model row (key fields):")
    show = {k: best.get(k) for k in ["model", "dist", "bic", "aic", "persistence", "half_life_days", "mu", "omega", "alpha[1]", "beta[1]", "gamma[1]", "nu"]}
    print(show)
    print("\nConditional vol summary (annualized sqrt(365)):")
    print(stats)


if __name__ == "__main__":
    main()