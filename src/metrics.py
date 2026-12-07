import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TARGET_MAP = {
    "g1": "ENF_DENGUE",
    "g2": "ENF_MALARIA",
    "h1": "H1_INUNDACION_OCURRE",
    "h2": "H2_MOV_MASA_OCURRE",
    "h3": "H3_VENDAVAL_GRANIZO_OCURRE",
}

TASK_WEIGHTS = {"g1": 0.47 / 2, "g2": 0.47 / 2, "h1": 0.53 / 3, "h2": 0.53 / 3, "h3": 0.53 / 3}
LEAD_WEIGHTS = {1: 0.30, 2: 0.35, 3: 0.35}


def weighted_rmsle(y_true: np.ndarray, y_pred: np.ndarray, pop: np.ndarray) -> float:
    y_pred = np.clip(y_pred, 0.0, None)
    w = np.sqrt(pop)
    w = w / w.sum()
    return float(np.sqrt(np.sum(w * (np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def compute_climatology(train_df: pd.DataFrame, max_year: int) -> pd.DataFrame:
    """Media histórica (2007..max_year) por municipio y mes calendario."""
    hist = train_df[train_df["year"] <= max_year]
    cols = list(TARGET_MAP.values())
    clim = hist.groupby(["dane_code", "month"], as_index=False)[cols].mean()
    return clim


def compute_cass(
    eval_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    clim_df: pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    """
    eval_df: columnas [dane_code, month, lead_months, POBLACION_DANE] + 5 targets reales.
    pred_df: columnas [dane_code, month, lead_months] + columnas [g1, g2, h1, h2, h3].
    clim_df: salida de compute_climatology().
    """
    df = eval_df.merge(pred_df, on=["dane_code", "month", "lead_months"], how="left")
    df = df.merge(clim_df, on=["dane_code", "month"], how="left", suffixes=("", "_clim"))

    rows = []
    for target_id, col in TARGET_MAP.items():
        for lead in (1, 2, 3):
            sub = df[df["lead_months"] == lead].dropna(subset=[col, target_id, f"{col}_clim"])
            y_true = sub[col].to_numpy()
            y_pred = sub[target_id].to_numpy()
            y_clim = sub[f"{col}_clim"].to_numpy()
            weight = TASK_WEIGHTS[target_id] * LEAD_WEIGHTS[lead]

            if target_id.startswith("g"):
                pop = sub["POBLACION_DANE"].to_numpy()
                m_pred = weighted_rmsle(y_true, y_pred, pop)
                m_clim = weighted_rmsle(y_true, y_clim, pop)
                ss = 1.0 - (m_pred / m_clim) if m_clim > 0 else 0.0
            else:
                if y_true.sum() == 0:
                    continue
                m_pred = average_precision_score(y_true, y_pred)
                m_clim = average_precision_score(y_true, y_clim)
                ss = (m_pred - m_clim) / (1.0 - m_clim) if m_clim < 1.0 else 0.0

            rows.append({
                "target": target_id,
                "lead": lead,
                "metric_pred": m_pred,
                "metric_clim": m_clim,
                "skill_score": ss,
                "weight": weight,
            })

    breakdown = pd.DataFrame(rows)
    cass = float((breakdown["skill_score"] * breakdown["weight"]).sum() / breakdown["weight"].sum())
    return cass, breakdown