import numpy as np
import pandas as pd
from src.metrics import TARGET_MAP, compute_climatology

CLIMATE_COLS = [
    "PREC_MEAN", "INDICE_PREC_MEAN", "PREC_3M", "INDICE_PREC_3M",
    "DIAS_LLUVIA_FUERTE", "TMED_MEAN", "ANOM_TMED_MEAN",
    "HR_MEAN", "HSUELO_SUP_MEAN", "ANOM_HSUELO_SUP", "HSUELO_RAIZ_MEAN",
]

STATIC_COLS = [
    "dane_depto", "POBLACION_DANE", "ALTITUD_CELDA_M",
    "NBI_2018", "IPM_DPTO_2023", "CLASE_AA",
]


def build_issue_features(hist_df: pd.DataFrame, issue_year: int) -> pd.DataFrame:
    """Construye features para los 1.121 municipios × 3 leads usando SOLO datos <= marzo de issue_year."""
    # 1. Datos de enero, febrero y marzo del año de corte
    q1 = hist_df[(hist_df["year"] == issue_year) & (hist_df["month"].isin([1, 2, 3]))]
    mar = q1[q1["month"] == 3].set_index("dane_code")
    feb = q1[q1["month"] == 2].set_index("dane_code")
    jan = q1[q1["month"] == 1].set_index("dane_code")

    # Últimos 12 meses (abril año anterior .. marzo issue_year)
    mask_12m = (
        ((hist_df["year"] == issue_year - 1) & (hist_df["month"] >= 4))
        | ((hist_df["year"] == issue_year) & (hist_df["month"] <= 3))
    )
    last_12m = hist_df[mask_12m].groupby("dane_code")

    # 2. Tabla base por municipio (estáticas + clima de marzo)
    base = mar[STATIC_COLS + CLIMATE_COLS].copy()
    base["log_pop"] = np.log1p(base["POBLACION_DANE"].fillna(0))

    # 3. Lags y tendencias de los 5 targets (solo hasta marzo)
    for tid, col in TARGET_MAP.items():
        base[f"{tid}_mar"] = mar[col]
        base[f"{tid}_feb"] = feb[col]
        base[f"{tid}_jan"] = jan[col]
        base[f"{tid}_mean3m"] = q1.groupby("dane_code")[col].mean()
        base[f"{tid}_mean12m"] = last_12m[col].mean()
        base[f"{tid}_trend"] = mar[col] - feb[col]

    base = base.reset_index()

    # 4. Expandir a los 3 meses objetivo (abril, mayo, junio) + climatología sin leakage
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
    return out