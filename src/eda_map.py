import pandas as pd

df = pd.read_csv("data/train.csv")

# 1. Enfermedades (conteos): ceros, percentiles y máximos
print("=== ENFERMEDADES (g1, g2) ===")
for col in ["ENF_DENGUE", "ENF_MALARIA"]:
    s = df[col].dropna()
    zero_pct = (s == 0).mean() * 100
    print(f"{col}: nulos={df[col].isna().sum()} | ceros={zero_pct:.1f}% | p50={s.median():.0f} | p95={s.quantile(0.95):.0f} | max={s.max():.0f}")

# 2. Emergencias (binarias): tasa global vs. tasa en abril-junio
print("\n=== EMERGENCIAS (h1, h2, h3) ===")
amj = df[df["month"].isin([4, 5, 6])]
for col in ["H1_INUNDACION_OCURRE", "H2_MOV_MASA_OCURRE", "H3_VENDAVAL_GRANIZO_OCURRE"]:
    print(f"{col}: global={df[col].mean()*100:.2f}% | Abr-Jun={amj[col].mean()*100:.2f}%")