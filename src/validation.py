import pandas as pd
from src.metrics import TARGET_MAP, compute_cass, compute_climatology

VAL_YEARS = (2021, 2022, 2023, 2024)


def make_fold(df: pd.DataFrame, val_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa historia <= marzo de val_year y evaluación = abril-junio de val_year."""
    hist_mask = (df["year"] < val_year) | ((df["year"] == val_year) & (df["month"] <= 3))
    eval_mask = (df["year"] == val_year) & (df["month"].isin([4, 5, 6]))

    train_hist = df.loc[hist_mask].copy()
    eval_df = df.loc[eval_mask].copy()
    eval_df["lead_months"] = eval_df["month"] - 3
    return train_hist, eval_df


def run_backtest(df: pd.DataFrame, predict_fn, val_years=VAL_YEARS) -> tuple[float, pd.DataFrame]:
    """Evalúa predict_fn(train_hist, eval_keys) en todos los cortes y devuelve CASS promedio."""
    fold_scores = []
    all_breakdowns = []

    for yr in val_years:
        train_hist, eval_df = make_fold(df, yr)
        clim_df = compute_climatology(train_hist, max_year=yr - 1)
        eval_keys = eval_df[["dane_code", "year", "month", "lead_months"]].copy()

        pred_df = predict_fn(train_hist, eval_keys)
        cass, breakdown = compute_cass(eval_df, pred_df, clim_df)
        breakdown["val_year"] = yr

        fold_scores.append({"val_year": yr, "cass": cass})
        all_breakdowns.append(breakdown)

    summary = pd.DataFrame(fold_scores)
    mean_cass = float(summary["cass"].mean())
    full_breakdown = pd.concat(all_breakdowns, ignore_index=True)
    return mean_cass, full_breakdown


# --- Baselines de verificación ---
def climatology_baseline(train_hist: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    val_year = int(eval_keys["year"].iloc[0])
    clim = compute_climatology(train_hist, max_year=val_year - 1)
    pred = eval_keys.merge(clim, on=["dane_code", "month"], how="left")
    return pred.rename(columns={v: k for k, v in TARGET_MAP.items()})


def persistence_baseline(train_hist: pd.DataFrame, eval_keys: pd.DataFrame) -> pd.DataFrame:
    val_year = int(eval_keys["year"].iloc[0])
    march = train_hist[(train_hist["year"] == val_year) & (train_hist["month"] == 3)]
    cols = ["dane_code"] + list(TARGET_MAP.values())
    pred = eval_keys.merge(march[cols], on="dane_code", how="left")
    return pred.rename(columns={v: k for k, v in TARGET_MAP.items()})


if __name__ == "__main__":
    df = pd.read_csv("data/train.csv")

    for name, fn in [("Climatología", climatology_baseline), ("Persistencia", persistence_baseline)]:
        mean_cass, bd = run_backtest(df, fn)
        by_target = bd.groupby("target")["skill_score"].mean().round(4).to_dict()
        print(f"{name:13s} | CASS medio (2021-2024): {mean_cass:+.4f} | por target: {by_target}")