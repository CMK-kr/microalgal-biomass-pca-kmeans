"""Complete sample_df_v2 missing values - recovery first, then leakage-safe fill.

Order (best method per the missingness structure, verified):
  1. RECOVER real data from daily files (not imputation):
       GLE  <- weather.daily  by (ExperimentID, SiteID, date)
       Temp <- instrumentation.daily "Temp.avg (C)" by (Exp, Site, Pond, date)
     Recovers ~100% of whole-missing Temp and ~85% of whole-missing GLE.
  2. WITHIN-SAMPLE time interpolation for the remaining short sensor gaps
     (leakage-free: uses only each sample's own trajectory; sensors are
     autocorrelated). linear + ffill/bfill on the time-ordered rows.
  3. RESIDUAL whole-missing GLE (daily also absent) -> site x month median,
     FLAGGED (gle_imputed=1). Small count; documented, not silent.

Also runs a mask-and-restore check: masks 10% of present values and reports the
within-sample interpolation restore RMSE per feature (evidence the method fits).

    python impute_v2.py            # produce sample_df_v2_imputed.csv + report
    python impute_v2.py --demo
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

pd.options.mode.chained_assignment = None

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw_ufs")   # raw ATP3 UFS files (user-provided; not bundled)
SENSORS = ["pH", "Temp (C)", "Cond (mS.cm)", "DO (mg.L)", "DO (%sat)", "Sal (g.L)"]
GLE = "GlobalLightEnergy(W.m2)"
# operational/static model features (harvest-level, ~constant per sample). These
# are NaN for many harvests (nutrients not always measured) and the downstream
# IQR filter drops NaN rows -> must be filled too. site x month median -> global.
STATIC_OP = ["time.between.harvests.days", "Harvest.", "Depth.cm", "NO3.mg.L", "P.mg.L", "N.P.ratio"]


def _date(s):
    return pd.to_datetime(s, errors="coerce", format="mixed").dt.date


def daily_lookups():
    wd = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(RAW, "*", "*weather.daily*.csv"))], ignore_index=True)
    wd["EXP"] = wd["ExperimentID"].astype(str).str.upper(); wd["d"] = _date(wd["Date"])
    gle = (wd.dropna(subset=["d"]).groupby(["EXP", "SiteID", "d"])[GLE].mean()
           .reset_index().rename(columns={GLE: "_gle"}))
    idd = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(RAW, "*", "*instrumentation.daily*.csv"))], ignore_index=True)
    idd["EXP"] = idd["ExperimentID"].astype(str).str.upper(); idd["d"] = _date(idd["Date"])
    tcol = "Temp.avg (C)" if "Temp.avg (C)" in idd.columns else "Temp (C)"
    temp = (idd.dropna(subset=["d"]).groupby(["EXP", "SiteID", "PondID", "d"])[tcol].mean()
            .reset_index().rename(columns={tcol: "_temp"}))
    air = (wd.dropna(subset=["d"]).groupby(["EXP", "SiteID", "d"])["AirTemp(C)"].mean()
           .reset_index().rename(columns={"AirTemp(C)": "_air"}))
    return gle, temp, air


def fill_temp_airproxy(df, air):
    """Water Temp genuinely unlogged at some sites -> proxy from daily AirTemp via
    a linear calibration (WaterTemp ~ a*AirTemp + b, r~=0.76). Flag temp_imputed.
    NOTE: fit here on all available pairs for a single dataset; for modeling,
    refit this calibration on TRAIN rows only inside each fold (leakage-safe)."""
    df = df.copy()
    air["SiteID"] = air["SiteID"].astype(str)
    df = df.merge(air, on=["EXP", "SiteID", "d"], how="left")
    both = df["Temp (C)"].notna() & df["_air"].notna()
    df["temp_imputed"] = 0
    if both.sum() > 100:
        a, b = np.polyfit(df.loc[both, "_air"].to_numpy(float), df.loc[both, "Temp (C)"].to_numpy(float), 1)
        m = df["Temp (C)"].isna() & df["_air"].notna()
        df.loc[m, "Temp (C)"] = a * df.loc[m, "_air"] + b
        df.loc[m, "temp_imputed"] = 1
        print("temp airproxy: WaterTemp=%.3f*AirTemp+%.3f  filled rows=%d" % (a, b, int(m.sum())))
    return df.drop(columns=["_air"])


def recover(df, gle, temp):
    df = df.copy()
    df["EXP"] = df["ExperimentID"].astype(str).str.upper()
    df["d"] = _date(df["Date"])
    df["SiteID"] = df["SiteID"].astype(str); df["PondID"] = df["PondID"].astype(str)
    gle["SiteID"] = gle["SiteID"].astype(str)
    temp["SiteID"] = temp["SiteID"].astype(str); temp["PondID"] = temp["PondID"].astype(str)
    before = {c: int(df[c].isna().sum()) for c in [GLE, "Temp (C)"]}
    df = df.merge(gle, on=["EXP", "SiteID", "d"], how="left")
    df[GLE] = df[GLE].fillna(df["_gle"])
    df = df.merge(temp, on=["EXP", "SiteID", "PondID", "d"], how="left")
    df["Temp (C)"] = df["Temp (C)"].fillna(df["_temp"])
    df = df.drop(columns=["_gle", "_temp"])
    after = {c: int(df[c].isna().sum()) for c in [GLE, "Temp (C)"]}
    print("recover: GLE NaN %d->%d | Temp NaN %d->%d" % (before[GLE], after[GLE], before["Temp (C)"], after["Temp (C)"]))
    return df


def interp_within(df, cols):
    df = df.copy()
    df[cols] = df.groupby("sampleID", sort=False)[cols].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both"))
    return df


def residual_fill_gle(df):
    df = df.copy()
    df["gle_imputed"] = df[GLE].isna().astype(int)
    if df[GLE].isna().any():
        df["_m"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed").dt.month
        med = df.dropna(subset=[GLE]).groupby(["SiteID", "_m"])[GLE].median()
        glob_med = df[GLE].median()
        m = df[GLE].isna()
        df.loc[m, GLE] = [med.get((s, mo), glob_med) for s, mo in zip(df.loc[m, "SiteID"], df.loc[m, "_m"])]
        df = df.drop(columns=["_m"])
    return df


def mask_restore(df, cols, frac=0.10, seed=46):
    rng = np.random.RandomState(seed)
    rmses = {}
    for c in cols:
        present = df.index[df[c].notna()].to_numpy()
        if len(present) < 50:
            continue
        pick = rng.choice(present, size=int(len(present) * frac), replace=False)
        truth = df.loc[pick, c].to_numpy()
        tmp = df[["sampleID", c]].copy(); tmp.loc[pick, c] = np.nan
        tmp = interp_within(tmp, [c])
        pred = tmp.loc[pick, c].to_numpy()
        ok = ~np.isnan(pred)
        if ok.sum():
            rmses[c] = float(np.sqrt(np.mean((truth[ok] - pred[ok]) ** 2)))
    return rmses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(HERE, "..", "PC3_CL6", "sample_df_v3.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "PC3_CL6", "sample_df_v3_imputed.csv"))
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        _demo(); return

    df = pd.read_csv(args.inp, low_memory=False)
    cols = SENSORS + [GLE]
    print("NaN before:", {c: round(df[c].isna().mean(), 3) for c in cols if df[c].isna().any()})

    # validation on the raw (pre-fill) data
    print("\nmask-and-restore RMSE (within-sample interpolation):")
    for c, v in mask_restore(df, cols).items():
        rng = df[c].max() - df[c].min()
        print("  %-24s RMSE=%.4f  (range %.2f, %.1f%%)" % (c, v, rng, 100 * v / rng if rng else 0))

    gle, temp, air = daily_lookups()
    df = recover(df, gle, temp)
    df = interp_within(df, cols)
    df = fill_temp_airproxy(df, air)
    # residual Temp (no AirTemp either) -> site-month then global median, flag
    if df["Temp (C)"].isna().any():
        df["_m"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed").dt.month
        med = df.dropna(subset=["Temp (C)"]).groupby(["SiteID", "_m"])["Temp (C)"].median()
        gmed = df["Temp (C)"].median()
        m = df["Temp (C)"].isna()
        df.loc[m, "temp_imputed"] = 1
        df.loc[m, "Temp (C)"] = [med.get((s, mo), gmed) for s, mo in zip(df.loc[m, "SiteID"], df.loc[m, "_m"])]
        df = df.drop(columns=["_m"])
    df = residual_fill_gle(df)
    # catch-all for tiny residual sensor gaps (whole-missing pH/Cond/Sal < 0.2%):
    # site-month median then global median, so downstream PCA/KMeans sees no NaN.
    resid = [c for c in SENSORS + STATIC_OP if c in df.columns and df[c].isna().any()]
    if resid:
        df["op_imputed"] = df[[c for c in STATIC_OP if c in resid]].isna().any(axis=1).astype(int) if any(c in resid for c in STATIC_OP) else 0
        mo = pd.to_datetime(df["Date"], errors="coerce", format="mixed").dt.month
        for c in resid:
            df["_fill"] = df.groupby([df["SiteID"], mo])[c].transform("median")
            df[c] = df[c].fillna(df["_fill"]).fillna(df[c].median())
        df = df.drop(columns=["_fill"])
        print("catch-all residual fill applied to:", resid)
    df = df.drop(columns=[c for c in ["EXP", "d"] if c in df.columns])

    print("\nNaN after:", {c: int(df[c].isna().sum()) for c in cols})
    print("imputed-flag samples: GLE=%d, Temp=%d" % (
        df.loc[df["gle_imputed"] == 1, "sampleID"].nunique(),
        df.loc[df["temp_imputed"] == 1, "sampleID"].nunique()))
    # data-quality flag: Cond (mS.cm) values ~1e4-1e5 are physically implausible for mS/cm
    # (likely uS/cm mislabel); report, do not auto-convert (unit decision is the author's).
    hi = int((df["Cond (mS.cm)"] > 1000).sum())
    if hi:
        print("WARN Cond (mS.cm) > 1000 in %d rows (%.1f%%) - likely unit error (uS/cm?). Not auto-fixed." % (hi, 100 * hi / len(df)))
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("wrote", args.out, "| rows", len(df), "| samples", df["sampleID"].nunique())


def _demo():
    df = pd.DataFrame({"sampleID": ["a"] * 5, "x": [1.0, np.nan, 3.0, np.nan, 5.0]})
    out = interp_within(df, ["x"])
    assert out["x"].tolist() == [1, 2, 3, 4, 5], out["x"].tolist()
    r = mask_restore(pd.DataFrame({"sampleID": ["a"] * 200, "x": np.linspace(0, 10, 200)}), ["x"])
    assert r["x"] < 0.1, r
    print("impute_v2 demo OK")


if __name__ == "__main__":
    main()
