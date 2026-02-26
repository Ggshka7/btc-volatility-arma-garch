import numpy as np
import pandas as pd
from arch import arch_model

RETURNS_CSV = "btc_log_returns_daily_2014-09-01_to_today.csv"
OUT_PARAMS_CSV = "best_model_params_with_pvalues.csv"

def main():
    y = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True).iloc[:, 0].dropna().astype(float) * 100.0

    am = arch_model(
        y,
        mean="Constant",
        vol="EGARCH",
        p=1, o=1, q=1,
        dist="t",
        rescale=False
    )
    res = am.fit(disp="off")

    df = pd.DataFrame({
        "param": res.params.index,
        "value": res.params.values,
        "std_err": res.std_err.values,
        "t_stat": res.tvalues.values,
        "p_value": res.pvalues.values
    })
    df.to_csv(OUT_PARAMS_CSV, index=False)

    print("OK")
    print(f"Saved: {OUT_PARAMS_CSV}")
    print(df)

if __name__ == "__main__":
    main()