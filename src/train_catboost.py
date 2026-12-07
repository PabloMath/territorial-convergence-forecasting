import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.features import build_issue_features
from src.metrics import TARGET_MAP
from src.validation import run_backtest

SEEDS = [42, 1024, 2025]
CAT_COLS = ["dane_depto", "CLASE_AA"]
DROP_COLS = {"dane_code", "year", "month"}


def _prepare_catboost_df(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].astype("object").fillna("MISSING").astype(str)
    return X


def catboost_predict(hist_df: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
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
    cat_cols = [c for c in CAT_COLS if c in feature_cols]

    X_test = _prepare_catboost_df(test_panel, feature_cols)
    preds = eval_keys.copy()
    cat_indices = [c for c in CAT_COLS if c in feature_cols]

    for tid, col in TARGET_MAP.items():
        valid = train_panel[col].notna()
        X_tr = _prepare_catboost_df(train_panel.loc[valid], feature_cols)
        y_tr = train_panel.loc[valid, col].to_numpy()

        if tid.startswith("g"):
            w_tr = np.sqrt(train_panel.loc[valid, "POBLACION_DANE"].fillna(1.0).to_numpy())
            log_preds = np.zeros(len(X_test), dtype=float)
            for seed in SEEDS:
                model = CatBoostRegressor(
                    loss_function="RMSE",
                    iterations=600,
                    learning_rate=0.04,
                    depth=6,
                    l2_leaf_reg=5.0,
                    random_seed=seed,
                    verbose=0,
                )
                model.fit(X_tr, np.log1p(y_tr), cat_features=cat_indices, sample_weight=w_tr)
                log_preds += model.predict(X_test) / len(SEEDS)
            preds[tid] = np.clip(np.expm1(log_preds), 0.0, None)
        else:
            prob_preds = np.zeros(len(X_test), dtype=float)
            for seed in SEEDS:
                model = CatBoostClassifier(
                    loss_function="Logloss",
                    iterations=500,
                    learning_rate=0.03,
                    depth=5,
                    l2_leaf_reg=10.0,
                    random_seed=seed,
                    verbose=0,
                )
                model.fit(X_tr, y_tr.astype(int), cat_features=cat_indices)
                prob_preds += model.predict_proba(X_test)[:, 1] / len(SEEDS)
            preds[tid] = np.clip(prob_preds, 0.0, 1.0)

    return preds


if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")
    mean_cass, bd = run_backtest(df, catboost_predict)
    by_target = bd.groupby("target")["skill_score"].mean().round(4).to_dict()
    by_year = bd.groupby("val_year").apply(
        lambda g: (g["skill_score"] * g["weight"]).sum() / g["weight"].sum()
    ).round(4).to_dict()

    print(f"CatBoost v1 | CASS medio (2021-2024): {mean_cass:+.4f}")
    print(f"Por target:  {by_target}")
    print(f"Por año:     {by_year}")