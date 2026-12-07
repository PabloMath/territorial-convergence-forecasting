import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import build_issue_features
from src.metrics import TARGET_MAP
from src.validation import run_backtest

CAT_COLS = ["dane_depto", "CLASE_AA"]
DROP_COLS = {"dane_code", "year", "month"}


def _prepare_xgb_df(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].astype("object").fillna("MISSING").astype(str).astype("category")
    return X


def xgb_predict(hist_df: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    target_year = int(eval_keys["year"].iloc[0])

    # Construir panel de entrenamiento (2008 .. target_year - 1) sin leakage
    train_frames = []
    for y in range(2008, target_year):
        feats = build_issue_features(hist_df, issue_year=y)
        truth = hist_df[
            (hist_df["year"] == y) & (hist_df["month"].isin([4, 5, 6]))
        ][["dane_code", "year", "month"] + list(TARGET_MAP.values())]
        merged = feats.merge(truth, on=["dane_code", "year", "month"], how="inner")
        train_frames.append(merged)

    train_panel = pd.concat(train_frames, ignore_index=True)
    test_feats = build_issue_features(hist_df, issue_year=target_year)
    test_panel = eval_keys.merge(
        test_feats, on=["dane_code", "year", "month", "lead_months"], how="left"
    )

    target_cols = set(TARGET_MAP.values())
    feature_cols = [c for c in test_feats.columns if c not in DROP_COLS and c not in target_cols]

    X_test = _prepare_xgb_df(test_panel, feature_cols)
    preds = eval_keys.copy()

    for tid, col in TARGET_MAP.items():
        valid = train_panel[col].notna()
        X_tr = _prepare_xgb_df(train_panel.loc[valid], feature_cols)
        y_tr = train_panel.loc[valid, col].to_numpy()

        if tid.startswith("g"):
            w_tr = np.sqrt(train_panel.loc[valid, "POBLACION_DANE"].fillna(1.0).to_numpy())
            model = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                enable_categorical=True,
                n_estimators=500,
                learning_rate=0.03,
                max_depth=5,
                min_child_weight=30,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_tr, np.log1p(y_tr), sample_weight=w_tr)
            preds[tid] = np.clip(np.expm1(model.predict(X_test)), 0.0, None)
        else:
            model = xgb.XGBClassifier(
                objective="binary:logistic",
                tree_method="hist",
                enable_categorical=True,
                n_estimators=400,
                learning_rate=0.02,
                max_depth=4,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_tr, y_tr.astype(int))
            preds[tid] = np.clip(model.predict_proba(X_test)[:, 1], 0.0, 1.0)

    return preds


if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")
    mean_cass, bd = run_backtest(df, xgb_predict)
    by_target = bd.groupby("target")["skill_score"].mean().round(4).to_dict()
    by_year = bd.groupby("val_year").apply(
        lambda g: (g["skill_score"] * g["weight"]).sum() / g["weight"].sum()
    ).round(4).to_dict()

    print(f"XGBoost v4 | CASS medio (2021-2024): {mean_cass:+.4f}")
    print(f"Por target:  {by_target}")
    print(f"Por año:     {by_year}")