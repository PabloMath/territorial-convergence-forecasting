import numpy as np
import pandas as pd

from src.metrics import TARGET_MAP
from src.train_catboost import catboost_predict
from src.train_lgbm import lgbm_predict
from src.train_xgb import xgb_predict
from src.validation import run_backtest

# Pesos (LGBM, CatBoost, XGBoost) por target según desempeño en CV
WEIGHTS = {
    "g1": (0.50, 0.25, 0.25),
    "g2": (0.50, 0.25, 0.25),
    "h1": (0.50, 0.20, 0.30),
    "h2": (0.40, 0.15, 0.45),
    "h3": (0.25, 0.30, 0.45),
}


def ensemble_predict(hist_df: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    p_lgb = lgbm_predict(hist_df, eval_keys)
    p_cat = catboost_predict(hist_df, eval_keys)
    p_xgb = xgb_predict(hist_df, eval_keys)

    preds = eval_keys.copy()
    for tid in TARGET_MAP.keys():
        w_l, w_c, w_x = WEIGHTS[tid]
        if tid.startswith("g"):
            log_blend = (
                w_l * np.log1p(p_lgb[tid].to_numpy())
                + w_c * np.log1p(p_cat[tid].to_numpy())
                + w_x * np.log1p(p_xgb[tid].to_numpy())
            )
            preds[tid] = np.clip(np.expm1(log_blend), 0.0, None)
        else:
            prob_blend = (
                w_l * p_lgb[tid].to_numpy()
                + w_c * p_cat[tid].to_numpy()
                + w_x * p_xgb[tid].to_numpy()
            )
            preds[tid] = np.clip(prob_blend, 0.0, 1.0)

    return preds


if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")
    mean_cass, bd = run_backtest(df, ensemble_predict)
    by_target = bd.groupby("target")["skill_score"].mean().round(4).to_dict()
    by_year = bd.groupby("val_year").apply(
        lambda g: (g["skill_score"] * g["weight"]).sum() / g["weight"].sum()
    ).round(4).to_dict()

    print(f"Ensemble v4 (LGBM + CatBoost + XGBoost) | CASS medio (2021-2024): {mean_cass:+.4f}")
    print(f"Por target:  {by_target}")
    print(f"Por año:     {by_year}")