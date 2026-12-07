import numpy as np
import pandas as pd

from src.metrics import TARGET_MAP
from src.train_catboost import catboost_predict
from src.train_lgbm import lgbm_predict
from src.validation import run_backtest

W_LGBM = 0.65
W_CAT = 0.35


def ensemble_predict(hist_df: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    p_lgb = lgbm_predict(hist_df, eval_keys)
    p_cat = catboost_predict(hist_df, eval_keys)

    preds = eval_keys.copy()
    for tid in TARGET_MAP.keys():
        if tid.startswith("g"):
            # Promedio en espacio log1p (alineado con RMSLE ponderado)
            log_blend = (
                W_LGBM * np.log1p(p_lgb[tid].to_numpy())
                + W_CAT * np.log1p(p_cat[tid].to_numpy())
            )
            preds[tid] = np.clip(np.expm1(log_blend), 0.0, None)
        else:
            # Promedio de probabilidades para ranking (AP)
            prob_blend = (
                W_LGBM * p_lgb[tid].to_numpy()
                + W_CAT * p_cat[tid].to_numpy()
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

    print(f"Ensemble v3 (65% LGBM + 35% CatBoost) | CASS medio (2021-2024): {mean_cass:+.4f}")
    print(f"Por target:  {by_target}")
    print(f"Por año:     {by_year}")