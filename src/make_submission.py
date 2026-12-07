import numpy as np
import pandas as pd

from src.metrics import TARGET_MAP
from src.ensemble import ensemble_predict

def main():
    train_df = pd.read_csv("data/train.csv")
    sample_sub = pd.read_csv("data/sample_submission.csv")

    eval_keys = (
        sample_sub[["dane_code", "year", "month", "lead_months"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print("Entrenando Ensemble v4 (LGBM + CatBoost + XGBoost) con historia completa (2008-2024)...")
    preds_wide = ensemble_predict(train_df, eval_keys)

    # Pasar de formato ancho (g1..h3) a formato largo (16.815 filas)
    preds_long = preds_wide.melt(
        id_vars=["dane_code", "year", "month", "lead_months"],
        value_vars=list(TARGET_MAP.keys()),
        var_name="target_id",
        value_name="prediction",
    )

    preds_long["row_id"] = (
        preds_long["dane_code"].astype(int).astype(str)
        + "-" + preds_long["year"].astype(int).astype(str)
        + "-" + preds_long["month"].astype(int).astype(str)
        + "-" + preds_long["lead_months"].astype(int).astype(str)
        + "-" + preds_long["target_id"]
    )

    # Alinear exactamente con el orden de sample_submission.csv
    sub = sample_sub[["row_id"]].merge(preds_long[["row_id", "prediction"]], on="row_id", how="left")

    # Validaciones de integridad antes de guardar
    assert len(sub) == 16815, f"Filas esperadas: 16815, obtenidas: {len(sub)}"
    assert sub["prediction"].notna().all(), "Hay valores NaN en las predicciones"
    assert np.isfinite(sub["prediction"]).all(), "Hay valores infinitos en las predicciones"

    is_g = sub["row_id"].str.endswith(("-g1", "-g2"))
    is_h = ~is_g
    assert (sub.loc[is_g, "prediction"] >= 0).all(), "Hay predicciones negativas en g1/g2"
    assert sub.loc[is_h, "prediction"].between(0, 1).all(), "Hay probabilidades fuera de [0, 1] en h1-h3"

    out_path = "submission_ensemble_v4.csv"
    sub.to_csv(out_path, index=False)
    print(f"Listo: {out_path} guardado ({len(sub)} filas, 0 nulos).")
    print(sub.head())


if __name__ == "__main__":
    main()