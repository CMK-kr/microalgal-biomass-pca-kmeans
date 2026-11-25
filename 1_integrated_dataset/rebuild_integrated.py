"""Rebuild the integrated UFS dataset by the harvest-window method (Eq 1-2),
including sources the original ETL missed.

Method (per the manuscript):
  * A harvest event = a row in summary.combined with a valid AFDW..g.L.
  * Window = [End - time.between.harvests.days, End], End = harvest DateTime.
  * Attach instrumentation (sensor time series) rows of the same
    (ExperimentID, SiteID, PondID) whose DateTime falls in the window.
  * Attach daily weather GlobalLightEnergy(W.m2) by (SiteID, Date).
  * Attach the harvest's operational fields + AFDW target; add Y/M/D/H/Min.

Improvement over the shipped sample_df: instrumentation is discovered by CONTENT
(ExperimentID), not by a fixed filename pattern, so the non-standard files
`UFS-4 KA32 Complete Instrumentation Data.csv` (SEP102014) and the numeric-
prefixed `4. instrumentation.oct172013...` (OCT172013) are included. This
recovers the entire dropped UFS-4/SEP102014 experiment.

    python rebuild_integrated.py [--raw-dir DIR] [--out CSV] [--exclude-crash]
    python rebuild_integrated.py --demo
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

pd.options.mode.chained_assignment = None

DEFAULT_RAW = os.path.join(os.path.dirname(__file__), "raw_ufs")  # raw ATP3 UFS files (user-provided; not bundled)

EXP2UFS = {
    "OCT172013": "UFS-1", "APR032014": "UFS-2", "JUN112014": "UFS-3",
    "JUL252014": "UFS-3", "SEP102014": "UFS-4", "OCT222014": "UFS-4",
    "DEC162014": "UFS-5", "JAN292015": "UFS-5", "MAR122015": "UFS-6",
    "MAY052015": "UFS-6", "JUN172015": "UFS-7",
}

SENSOR_COLS = ["pH", "Temp (C)", "Cond (mS.cm)", "DO (mg.L)", "DO (%sat)", "Sal (g.L)", "PAR (umol.m2.s)"]
# NO3.demand.g.N.g.AFDW dropped: it is computed FROM AFDW (direct target leakage).
# Remaining endpoint-measured fields (NO3/P/Depth/Harvest.Vol) are kept but are
# harvest-endpoint values -> using them as predictors is information leakage (C09);
# flagged for the author, not silently used as "environmental drivers".
HARVEST_FIELDS = ["time.between.harvests.days", "Harvest.", "Harvest.Vol..L.", "AFDW..g.L.",
                  "AFDW..g.", "Depth.cm", "NO3.mg.L", "P.mg.L", "N.P.ratio", "crash"]
ENDPOINT_FEATURES = ["Harvest.", "Harvest.Vol..L.", "Depth.cm", "NO3.mg.L", "P.mg.L", "N.P.ratio"]


def crashed(series):
    # crash column is blank/NaN normally, "yes"/"Yes" when the pond crashed.
    s = series.astype(str).str.strip().str.lower()
    return s.isin(["yes", "y", "true", "1", "crash", "crashed"])


def _is(name, must, nots=()):
    n = os.path.basename(name).lower()
    return must in n and n.endswith(".csv") and all(x not in n for x in nots)


def discover(raw_dir):
    summ = [f for f in glob.glob(os.path.join(raw_dir, "*", "*.csv")) if _is(f, "summary.combined")]
    inst = [f for f in glob.glob(os.path.join(raw_dir, "*", "*.csv"))
            if ("instrument" in os.path.basename(f).lower() and f.lower().endswith(".csv")
                and ".daily." not in os.path.basename(f).lower() and "definition" not in os.path.basename(f).lower())]
    wx = [f for f in glob.glob(os.path.join(raw_dir, "*", "*.csv"))
          if ("weather" in os.path.basename(f).lower() and f.lower().endswith(".csv")
              and ".daily." not in os.path.basename(f).lower() and "definition" not in os.path.basename(f).lower())]
    return summ, inst, wx


def load_concat(files, need=None):
    out = []
    for f in files:
        try:
            d = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print("  skip %s (%s)" % (os.path.basename(f), str(e)[:40])); continue
        if need and not set(need) <= set(d.columns):
            continue
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def to_dt(s):
    # files use different datetime formats (e.g. "04-03-2014 09:56" vs "9/10/14 8:44");
    # format="mixed" parses each element by its own format instead of locking one.
    return pd.to_datetime(s, errors="coerce", format="mixed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=DEFAULT_RAW)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "PC3_CL6", "sample_df_v3.csv"))
    ap.add_argument("--keep-crash", action="store_true", help="keep crashed harvests (default: exclude)")
    ap.add_argument("--allow-overlap", action="store_true", help="keep overlapping windows (default: clip to previous harvest end)")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        _demo(); return

    summ_f, inst_f, wx_f = discover(args.raw_dir)
    print("discovered: %d summary, %d instrumentation, %d weather files" % (len(summ_f), len(inst_f), len(wx_f)))

    # --- instrumentation ---
    inst = load_concat(inst_f, need=["ExperimentID", "SiteID", "PondID", "DateTime"])
    inst["EXP"] = inst["ExperimentID"].astype(str).str.upper()
    inst["dt"] = to_dt(inst["DateTime"])
    inst = inst.dropna(subset=["dt"])
    for c in SENSOR_COLS:
        if c not in inst.columns:
            inst[c] = np.nan
    print("instrumentation rows:", len(inst), "| EXP covered:", sorted(inst["EXP"].unique()))

    # --- weather -> daily GLE by (SiteID, Date) ---
    wx = load_concat(wx_f)
    gle_col = next((c for c in wx.columns if "GlobalLightEnergy" in c), None)
    wx["EXP"] = wx["ExperimentID"].astype(str).str.upper() if "ExperimentID" in wx.columns else ""
    wx["d"] = to_dt(wx["Date"]).dt.date if "Date" in wx.columns else pd.NaT
    gle = (wx.dropna(subset=["d"]).groupby(["SiteID", "d"])[gle_col].mean().rename("GlobalLightEnergy(W.m2)")
           if gle_col else pd.Series(dtype=float))

    # --- summary.combined harvest events ---
    summ = load_concat(summ_f, need=["SiteID", "ExperimentID", "PondID", "DateTime", "AFDW..g.L."])
    summ["EXP"] = summ["ExperimentID"].astype(str).str.upper()
    summ["AFDW"] = pd.to_numeric(summ["AFDW..g.L."], errors="coerce")
    summ["Hn"] = pd.to_numeric(summ["Harvest."], errors="coerce")
    summ["tbh"] = pd.to_numeric(summ["time.between.harvests.days"], errors="coerce")
    summ["end"] = to_dt(summ["DateTime"])
    harv = summ[summ["AFDW"].notna() & summ["Hn"].notna() & summ["end"].notna()].copy()
    harv = harv[~harv["PondID"].astype(str).str.lower().eq("inoc")]
    n_crash = 0
    if not args.keep_crash and "crash" in harv.columns:
        cr = crashed(harv["crash"]); n_crash = int(cr.sum()); harv = harv[~cr]
    key = ["EXP", "SiteID", "PondID", "Hn"]
    # replicate analytical rows per harvest -> median AFDW (target); other fields constant
    for c in ["AFDW..g.L.", "AFDW..g."]:
        harv[c] = pd.to_numeric(harv[c], errors="coerce")
        harv[c] = harv.groupby(key)[c].transform("median")
    harv = harv.sort_values(key + ["end"]).drop_duplicates(key)
    harv["start"] = harv["end"] - pd.to_timedelta(harv["tbh"].fillna(0), unit="D")
    # C11: non-overlapping windows -> clip start to previous harvest's end (same pond)
    n_clip = 0
    if not args.allow_overlap:
        harv = harv.sort_values(["EXP", "SiteID", "PondID", "end"])
        prev_end = harv.groupby(["EXP", "SiteID", "PondID"])["end"].shift(1)
        clip = prev_end.notna() & (prev_end > harv["start"])
        n_clip = int(clip.sum())
        harv.loc[clip, "start"] = prev_end[clip]
    print("harvest events (unique EXP,Site,Pond,H#):", len(harv),
          "| crash excluded:", n_crash, "| windows clipped (C11):", n_clip)

    # --- window join ---
    inst_grp = {k: g.sort_values("dt") for k, g in inst.groupby(["EXP", "SiteID", "PondID"])}
    parts, no_inst = [], []
    for _, h in harv.iterrows():
        key = (h["EXP"], str(h["SiteID"]), str(h["PondID"]))
        g = inst_grp.get(key)
        if g is None:
            no_inst.append(h); continue
        sub = g[(g["dt"] >= h["start"]) & (g["dt"] <= h["end"])]
        if sub.empty:
            no_inst.append(h); continue
        r = sub[["SiteID", "PondID", "DateTime", "Date", "dt"] + SENSOR_COLS].copy()
        r["ExperimentID"] = h["EXP"]
        r["StrainID"] = sub["StrainID"].iloc[0] if "StrainID" in sub.columns else np.nan
        ufs = EXP2UFS.get(h["EXP"], "UFS-?")
        r["sampleID"] = "%s_%s_%s_%s_%s" % (ufs, h["EXP"], h["SiteID"], h["PondID"], h["Hn"])
        r["Start DateTime"] = h["start"]; r["End DateTime"] = h["end"]
        for c in HARVEST_FIELDS:
            r[c] = h[c] if c in h else np.nan
        r["Year"] = r["dt"].dt.year; r["Month"] = r["dt"].dt.month
        r["Day"] = r["dt"].dt.day; r["Hour"] = r["dt"].dt.hour; r["Minute"] = r["dt"].dt.minute
        r["_d"] = r["dt"].dt.date
        parts.append(r)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # attach GLE by (SiteID, date)
    if len(out) and len(gle):
        out = out.merge(gle.reset_index().rename(columns={"d": "_d"}), on=["SiteID", "_d"], how="left")
    out = out.drop(columns=[c for c in ["dt", "_d"] if c in out.columns])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    # --- report ---
    ns = out["sampleID"].nunique() if len(out) else 0
    print("\n=== rebuild report ===")
    print("harvest events:", len(harv), "| with instrumentation -> samples:", ns,
          "| no-instrumentation harvests:", len(no_inst))
    print("output rows:", len(out), "-> ", args.out)
    if len(out):
        per_ufs = out.drop_duplicates("sampleID")["sampleID"].str.split("_").str[0].value_counts().sort_index()
        print("samples per UFS:", per_ufs.to_dict())
        print("SEP102014 samples:", out[out["sampleID"].str.contains("_SEP102014_")]["sampleID"].nunique())
        na = out[SENSOR_COLS + ["GlobalLightEnergy(W.m2)"]].isna().mean().round(3)
        print("feature NaN rate:", {k: v for k, v in na.items() if v > 0})
    _compare_old(out)


def _compare_old(out):
    zp = os.path.join(os.path.dirname(__file__), "sample_df.zip")
    if not os.path.exists(zp) or not len(out):
        return
    import zipfile
    old = pd.read_csv(zipfile.ZipFile(zp).open("sample_df.csv"), low_memory=False)
    oldk = set(old["sampleID"].astype(str)); newk = set(out["sampleID"].astype(str))
    print("\n=== vs old sample_df ===")
    print("old samples:", len(oldk), "| new samples:", len(newk))
    print("recovered (new, not in old):", len(newk - oldk))
    print("lost (old, not in new):", len(oldk - newk))
    ex = sorted(newk - oldk)
    print("recovered EXP dist:", pd.Series([s.split("_")[1] for s in ex]).value_counts().to_dict() if ex else {})


def _demo():
    # window logic self-check
    inst = pd.DataFrame({"dt": pd.to_datetime(["2014-04-10", "2014-04-15", "2014-04-25"])})
    start, end = pd.Timestamp("2014-04-12"), pd.Timestamp("2014-04-20")
    sub = inst[(inst["dt"] >= start) & (inst["dt"] <= end)]
    assert len(sub) == 1 and sub["dt"].iloc[0] == pd.Timestamp("2014-04-15")
    assert EXP2UFS["SEP102014"] == "UFS-4"
    print("rebuild_integrated demo OK")


if __name__ == "__main__":
    main()
