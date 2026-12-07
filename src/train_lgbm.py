import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_issue_features
from src.metrics import TARGET_MAP
from src.validation import run_backtest

warnings.filterwarnings("ignore")

DROP_COLS = {"dane_code", "year", "month"}


def prepare_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for c in X.select_dtypes(include="object").columns:
        X[c] = X[c].astype("category")
    if "dane_depto" in X.columns:
        X["dane_depto"] = X["dane_depto"].astype("category")
    return X


def build_training_panel(train_hist: pd.DataFrame, val_year: int) -> pd.DataFrame:
    """Construye el panel de entrenamiento (cortes al 31 de marzo desde 2008 hasta val_year - 1)."""
    frames = []
    target_cols = list(TARGET_MAP.values())

    for yr in range(2008, val_year):
        hist_yr = train_hist[(train_hist["year"] < yr) | ((train_hist["year"] == yr) & (train_hist["month"] <= 3))]
        feats = build_issue_features(hist_yr, issue_year=yr)

        y_yr = train_hist[(train_hist["year"] == yr) & (train_hist["month"].isin([4, 5, 6]))][
            ["dane_code", "month"] + target_cols
        ]
        merged = feats.merge(y_yr, on=["dane_code", "month"], how="inner")
        frames.append(merged)

    return pd.concat(frames, ignore_index=True)


def lgbm_predict(train_hist: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    val_year = int(eval_keys["year"].iloc[0])

    train_panel = build_training_panel(train_hist, val_year)
    test_feats = build_issue_features(train_hist, issue_year=val_year)

    target_cols = set(TARGET_MAP.values())
    feature_cols = [c for c in test_feats.columns if c not in DROP_COLS and c not in target_cols]

    X_train_full = prepare_X(train_panel, feature_cols)
    X_test = prepare_X(test_feats, feature_cols)

    preds = test_feats[["dane_code", "month", "lead_months"]].copy()

    for tid, col in TARGET_MAP.items():
        valid = train_panel[col].notna()
        X_tr = X_train_full.loc[valid]
        y_tr = train_panel.loc[valid, col].to_numpy()

        if tid.startswith("g"):
            w_tr = np.sqrt(train_panel.loc[valid, "POBLACION_DANE"].fillna(1.0).to_numpy())
            model = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=23,
                min_child_samples=50,
                reg_alpha=1.0,
                reg_lambda=5.0,
                colsample_bytree=0.7,
                subsample=0.8,
                subsample_freq=1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(X_tr, np.log1p(y_tr), sample_weight=w_tr)
            preds[tid] = np.clip(np.expm1(model.predict(X_test)), 0.0, None)
        else:
            model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=400,
                learning_rate=0.02,
                num_leaves=15,
                min_child_samples=100,
                reg_alpha=1.0,
                reg_lambda=10.0,
                colsample_bytree=0.6,
                subsample=0.8,
                subsample_freq=1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(X_tr, y_tr.astype(int))
            preds[tid] = np.clip(model.predict_proba(X_test)[:, 1], 0.0, 1.0)

    return eval_keys.merge(preds, on=["dane_code", "month", "lead_months"], how="left")


if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")
    mean_cass, bd = run_backtest(df, lgbm_predict)
    by_target = bd.groupby("target")["skill_score"].mean().round(4).to_dict()
    by_year = bd.groupby("val_year").apply(
        lambda g: (g["skill_score"] * g["weight"]).sum() / g["weight"].sum()
    ).round(4).to_dict()

    print(f"LightGBM v1 | CASS medio (2021-2024): {mean_cass:+.4f}")
    print(f"Por target:  {by_target}")
    print(f"Por año:     {by_year}")