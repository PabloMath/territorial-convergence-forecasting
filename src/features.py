import numpy as np
import pandas as pd
from src.metrics import TARGET_MAP, compute_climatology

CLIMATE_COLS = [
    "PREC_MEAN", "INDICE_PREC_MEAN", "PREC_3M", "INDICE_PREC_3M",
    "PREC_MAX_DIA", "DIAS_LLUVIA", "DIAS_LLUVIA_FUERTE",
    "TMED_MEAN", "ANOM_TMED_MEAN", "ANOM_TMAX_MEAN",
    "HR_MEAN", "ANOM_HR_MEAN", "TDEW_MEAN", "RAD_SOLAR_MEAN",
    "HSUELO_SUP_MEAN", "ANOM_HSUELO_SUP", "HSUELO_RAIZ_MEAN",
    "VIENTO_MEAN", "NUBOSIDAD_MEAN",
]

STATIC_COLS = [
    "dane_depto", "POBLACION_DANE", "ALTITUD_CELDA_M",
    "NBI_2018", "IPM_DPTO_2023", "CLASE_AA",
]


def build_issue_features(hist_df: pd.DataFrame, issue_year: int) -> pd.DataFrame:
    """Construye features v3 (municipales + severidad UNGRD + departamentales + anomalías) <= marzo de issue_year."""
    q1 = hist_df[(hist_df["year"] == issue_year) & (hist_df["month"].isin([1, 2, 3]))]
    mar = q1[q1["month"] == 3].set_index("dane_code")
    feb = q1[q1["month"] == 2].set_index("dane_code")
    jan = q1[q1["month"] == 1].set_index("dane_code")

    mask_6m = (
        ((hist_df["year"] == issue_year - 1) & (hist_df["month"] >= 10))
        | ((hist_df["year"] == issue_year) & (hist_df["month"] <= 3))
    )
    mask_12m = (
        ((hist_df["year"] == issue_year - 1) & (hist_df["month"] >= 4))
        | ((hist_df["year"] == issue_year) & (hist_df["month"] <= 3))
    )
    g6m = hist_df[mask_6m].groupby("dane_code")
    g12m = hist_df[mask_12m].groupby("dane_code")

    # 1. Tabla base por municipio (estáticas + clima de marzo)
    base = mar[STATIC_COLS + CLIMATE_COLS].copy()
    base["log_pop"] = np.log1p(base["POBLACION_DANE"].fillna(0))
    if "ETV" in mar.columns:
        base["etv_mar"] = mar["ETV"]
        base["etv_mean3m"] = q1.groupby("dane_code")["ETV"].mean()

    # 2. Acumulados climáticos de 6 y 12 meses (saturación de suelo y lluvia)
    base["prec_sum6m"] = g6m["PREC_MEAN"].sum()
    base["prec_sum12m"] = g12m["PREC_MEAN"].sum()
    base["hsuelo_sup_mean6m"] = g6m["HSUELO_SUP_MEAN"].mean()
    base["hsuelo_raiz_mean6m"] = g6m["HSUELO_RAIZ_MEAN"].mean()
    base["dias_lluvia_fuerte_sum6m"] = g6m["DIAS_LLUVIA_FUERTE"].sum()
    
    # 4. Lags, tendencias y tasas de los 5 targets
    for tid, col in TARGET_MAP.items():
        base[f"{tid}_mar"] = mar[col]
        base[f"{tid}_feb"] = feb[col]
        base[f"{tid}_jan"] = jan[col]
        base[f"{tid}_mean3m"] = q1.groupby("dane_code")[col].mean()
        base[f"{tid}_mean6m"] = g6m[col].mean()
        base[f"{tid}_mean12m"] = g12m[col].mean()
        base[f"{tid}_trend_mar_feb"] = mar[col] - feb[col]
        base[f"{tid}_trend_mar_jan"] = mar[col] - jan[col]
        if tid.startswith("g"):
            base[f"{tid}_mar_log"] = np.log1p(mar[col].clip(lower=0))
            base[f"{tid}_rate_mar"] = mar[col] / (base["POBLACION_DANE"] + 1.0) * 1e5

    base = base.reset_index()

    # 5. Agregados espaciales por departamento (enfermedades + emergencias + clima)
    depto_cols = [
        "g1_mar", "g2_mar", "g1_mean3m", "g2_mean3m",
        "PREC_3M", "HSUELO_SUP_MEAN", "ANOM_HSUELO_SUP",
    ]

    depto_agg = base.groupby("dane_depto", as_index=False)[depto_cols].mean()
    depto_agg = depto_agg.rename(columns={c: f"depto_{c}" for c in depto_cols})
    base = base.merge(depto_agg, on="dane_depto", how="left")

    # 5b. Contexto macro-climático nacional en Q1 (proxy ENSO / régimen país)
    q1_cols = [c for c in ["ANOM_TMED_MEAN", "ANOM_HR_MEAN", "INDICE_PREC_3M"] if c in q1.columns]
    if q1_cols:
        nat_q1 = q1[q1_cols].mean().to_dict()
        for col_name, val in nat_q1.items():
            base[f"nat_q1_{col_name.lower()}"] = float(val)

    # 6. Expandir a los 3 leads (abril, mayo, junio) + climatología sin leakage
    clim = compute_climatology(hist_df, max_year=issue_year - 1)
    clim = clim.rename(columns={v: f"{k}_clim" for k, v in TARGET_MAP.items()})

    frames = []
    for lead in (1, 2, 3):
        f = base.copy()
        f["year"] = issue_year
        f["month"] = 3 + lead
        f["lead_months"] = lead
        frames.append(f)

    out = pd.concat(frames, ignore_index=True)
    out = out.merge(clim, on=["dane_code", "month"], how="left")

    # 7. Anomalías directas contra la climatología del mes objetivo
    for tid in TARGET_MAP.keys():
        out[f"{tid}_diff_clim"] = out[f"{tid}_mean3m"] - out[f"{tid}_clim"]
        out[f"{tid}_ratio_clim"] = (out[f"{tid}_mar"] + 1.0) / (out[f"{tid}_clim"] + 1.0)

    return out