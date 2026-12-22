"""Landmark extubation models, alternative event definitions and further sensitivity analyses.

  A  extubation with a day-3 landmark: patients alive and still ventilated at the end of trial day 3, time
     counted from that point; cause-specific Cox (unadjusted, + APACHE II, + day 1-3 doses, ridge),
     Fine-Gray with ICU death competing, proportional-hazards test, Harrell's C.
  B  event definition: the headline results recomputed under other event rules (raw runs; merge gap 3 s
     and 15 s; minimum run 3 s; an ascending minor-then-massive sequence counted once). The primary rule is
     rebuilt through the same code as the anchor row.
  C  the rise over device days: monitored time after extubation; the trend in ventilated time only, in
     patients with 7 full days, without each patient's last day, and by length of monitoring.
  D  size of the breathing change before onset: patient means and within-patient SDs of respiratory rate
     and minute ventilation during ventilation.
  E  feeding: delivery as a share of the prescription, unweighted and with inverse-probability-of-observation
     weights (missing feeding ratios depend on the day's reflux and device day).

Run from the repository root:  python scripts/sensitivity_analyses.py
Writes OUT_DIR/explore/22_sensitivity.csv. Prints aggregate results only.
"""
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from config import DATA_DIR, OUT_DIR, DOSE_WORKBOOK  # noqa: E402
import glmm_poisson as gp  # noqa: E402

OUT, CL = OUT_DIR / "explore", DATA_DIR / "clinical"
T2, T3, T4 = DATA_DIR / "t2" / "minute", DATA_DIR / "t3", DATA_DIR / "t4"
XL = DOSE_WORKBOOK
DRUGS = {"Midazolam [mg]": ("midazolam_mg", 50), "Propofol [mg]": ("propofol_mg", 1000),
         "Fentanyl [mcg]": ("fentanyl_mcg", 1000), "Remifentanil [mcg]": ("remifentanil_mcg", 5000)}
EXCLUDED = {"002"}
LANDMARK_DAY = 3
rows = []


def add(part, item, est=None, lo=None, hi=None, p=None, n=None, note=None):
    rows.append({"part": part, "item": item, "estimate": est, "lo": lo, "hi": hi, "p": p, "n": n, "note": note})


def ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


def glmm(df, y, terms, offset_col):
    X, names = gp.design(df, terms)
    return gp.fit(df[y].to_numpy(), X, np.log(df[offset_col].to_numpy()), df.patient_id.to_numpy(),
                  names).table().set_index("term")


con = duckdb.connect()
con.sql("SET enable_progress_bar = false")
fr = pd.read_parquet(OUT / "frame_patient_day.parquet")
fr = fr[fr.in_analysis_set].copy()
fr["fid"] = fr.fid.astype(str).str[-3:]
fid2pid = fr.drop_duplicates("fid").set_index("fid").patient_id.to_dict()

# ======================================================================= A  day-3 landmark
le = pd.read_csv(DATA_DIR / "analysis" / "landmark_exposure.csv", dtype={"patient_id": str})
le = le[le.n_full_d1_3 >= 2]
op = pd.read_parquet(CL / "sealed" / "outcomes_patient.parquet")
op = op[op.arm == "treated"].drop(columns="arm")
x0 = le.merge(op, on="patient_id")
x0["reflux"] = np.log2(x0.episodes_per_h + 0.25)
x0["E"] = (~x0.icu_death.astype(bool)).astype(int)
x0["D"] = x0.icu_death.astype(bool).astype(int)

dose_ok = XL.exists()
if dose_ok:
    import openpyxl
    ws = openpyxl.load_workbook(XL, read_only=True, data_only=True)["Treated Group"]
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    ci = {h: hdr.index(h) for h in ["Record & System ID", "Start time (hh:mm)", *DRUGS]}
    recs = []
    for r in it:
        pid = r[ci["Record & System ID"]]
        if not isinstance(pid, str) or not pid.startswith("RMC1-"):
            continue
        rec = {"patient_id": pid[-3:], "start": r[ci["Start time (hh:mm)"]]}
        for h, (nm, _) in DRUGS.items():
            v = r[ci[h]]
            rec[nm] = float(v) if isinstance(v, (int, float)) else 0.0
        recs.append(rec)
    dose = pd.DataFrame(recs).dropna(subset=["start"])
    dose["study_date"] = (pd.to_datetime(dose.start) - pd.Timedelta(hours=7)).dt.date.astype(str)
    dose = dose.groupby(["patient_id", "study_date"], as_index=False)[[v[0] for v in DRUGS.values()]].sum()
    early = (fr[fr.clinical_day.between(1, 3)].merge(dose, on=["patient_id", "study_date"], how="left")
             .groupby("patient_id")[[v[0] for v in DRUGS.values()]].mean().reset_index())
    x0 = x0.merge(early, on="patient_id", how="left")
    for nm, unit in DRUGS.values():
        x0[nm + "_u"] = x0[nm].fillna(0) / unit
DCOLS = [v[0] + "_u" for v in DRUGS.values()] if dose_ok else []
if not dose_ok:
    print("Dose workbook not found: dose-adjusted models skipped.")

lm = x0[x0.ventilation_days > LANDMARK_DAY].copy()
lm["T"] = lm.ventilation_days - LANDMARK_DAY
add("A landmark", "patients with >= 2 full days on trial days 1-3 / alive and ventilated at day 3",
    len(x0), len(lm), n=len(lm),
    note=f"excluded by day 3: {int((x0.ventilation_days <= LANDMARK_DAY).sum())} "
         f"(extubated alive {int(((x0.ventilation_days <= LANDMARK_DAY) & (x0.E == 1)).sum())}, "
         f"died {int(((x0.ventilation_days <= LANDMARK_DAY) & (x0.D == 1)).sum())})")
add("A landmark", "events after the landmark: extubated alive / ICU deaths", int(lm.E.sum()), int(lm.D.sum()), n=len(lm))
add("A landmark", "median days from landmark to end of ventilation", lm["T"].median(), lm["T"].quantile(.25),
    lm["T"].quantile(.75), n=len(lm))


def cox(df, cols, label, pen=0.0, time="T"):
    m = CoxPHFitter(penalizer=pen).fit(df[cols + [time, "E"]], time, "E")
    s = m.summary.loc["reflux"]
    add("A landmark: cause-specific Cox, HR per doubling of the day 1-3 rate", label, s["exp(coef)"],
        s["exp(coef) lower 95%"], s["exp(coef) upper 95%"], s["p"], len(df),
        note=f"{int(df.E.sum())} events, {len(cols)} parameters")
    return m


cox(x0.assign(T=x0.ventilation_days), ["reflux", "apache2"],
    "reference: follow-up from trial day 1, without the landmark (as submitted), + APACHE II")
cox(lm, ["reflux"], "unadjusted")
m_ap = cox(lm, ["reflux", "apache2"], "+ APACHE II")
if dose_ok:
    cox(lm, ["reflux", "apache2"] + DCOLS, "+ APACHE II + day 1-3 doses (4 drugs)")
    cox(lm, ["reflux", "apache2"] + DCOLS, "+ APACHE II + doses, ridge (penalizer 0.1)", pen=0.1)
ph = proportional_hazard_test(m_ap, lm[["reflux", "apache2", "T", "E"]], time_transform="rank")
add("A landmark: checks", "Schoenfeld test, reflux term (+ APACHE II model)", ph.summary.loc["reflux", "test_statistic"],
    p=ph.summary.loc["reflux", "p"], n=len(lm))
for lab, cols in (("early event rate", ["reflux"]), ("APACHE II", ["apache2"]), ("both", ["reflux", "apache2"])):
    m = CoxPHFitter().fit(lm[cols + ["T", "E"]], "T", "E")
    add("A landmark: checks", f"Harrell's C, {lab}", m.concordance_index_, n=len(lm))

# Fine-Gray on the landmark cohort (deaths stay in the risk set with censoring weights)
cens = KaplanMeierFitter().fit(lm["T"], event_observed=((lm.E == 0) & (lm.D == 0)).astype(int))
G = lambda t: float(cens.survival_function_at_times(t).iloc[0])  # noqa: E731
times = np.sort(lm.loc[lm.E == 1, "T"].unique())
long = []
for _, r in lm.iterrows():
    if r.D == 1:
        later = [t for t in times if t > r["T"]]
        starts = [0.0] + later
        ends = [r["T"]] + later[1:] + ([times.max() + 1] if later else [])
        for a, b in zip(starts, ends):
            long.append({**r.to_dict(), "start": a, "stop": b, "Eev": 0,
                         "w": 1.0 if a == 0 else G(a) / max(G(r["T"]), 1e-9)})
    else:
        long.append({**r.to_dict(), "start": 0.0, "stop": r["T"], "Eev": int(r.E), "w": 1.0})
lg = pd.DataFrame(long)
lg = lg[lg.stop > lg.start]
lg["pid"] = lg.patient_id
for cols, label in ((["reflux", "apache2"], "Fine-Gray + APACHE II"),
                    (["reflux", "apache2"] + DCOLS, "Fine-Gray + APACHE II + day 1-3 doses (4 drugs)")):
    if label.endswith("drugs)") and not dose_ok:
        continue
    m = CoxTimeVaryingFitter().fit(lg[cols + ["pid", "start", "stop", "Eev", "w"]], id_col="pid", event_col="Eev",
                                   start_col="start", stop_col="stop", weights_col="w")
    s = m.summary.loc["reflux"]
    add("A landmark: Fine-Gray, subdistribution HR per doubling", label, s["exp(coef)"], s["exp(coef) lower 95%"],
        s["exp(coef) upper 95%"], s["p"], len(lm))

# device-timed landmark: end of device day 3 (07:00) to the last ventilated minute in the device log
dvt = con.sql(f"""SELECT right(folder_id, 3) AS fid, min(minute_pc) AS t0,
                         max(minute_pc) FILTER (WHERE ree_valid_frac >= 0.5) AS t_ext
                  FROM read_parquet('{T2.as_posix()}/*.parquet') WHERE monitor_s > 0 GROUP BY 1""").df()
dvt["t0"], dvt["t_ext"] = ns(dvt.t0), ns(dvt.t_ext)
dvt["lm_t"] = (dvt.t0 - pd.Timedelta(hours=7)).dt.normalize() + pd.Timedelta(days=LANDMARK_DAY, hours=7)
dvt["T_dev"] = (dvt.t_ext - dvt.lm_t).dt.total_seconds() / 86400
dvt["patient_id"] = dvt.fid.map(fid2pid)
xd = x0.merge(dvt[["patient_id", "T_dev"]], on="patient_id", how="inner")
xd = xd[xd.T_dev > 0].copy()
m = CoxPHFitter().fit(xd[["reflux", "apache2", "T_dev", "E"]], "T_dev", "E")
s_ = m.summary.loc["reflux"]
add("A landmark: cause-specific Cox, HR per doubling of the day 1-3 rate",
    "+ APACHE II, landmark and extubation timed from the device log", s_["exp(coef)"], s_["exp(coef) lower 95%"],
    s_["exp(coef) upper 95%"], s_["p"], len(xd), note=f"{int(xd.E.sum())} events; "
    f"Spearman of device and database days to extubation {xd.T_dev.corr(xd.ventilation_days, method='spearman'):.2f}")

# ======================================================================= B  event definitions
runs = con.sql(f"""SELECT right(folder_id, 3) AS fid, state, CAST(start_t AS TIMESTAMP) AS start_t,
                          CAST(end_t AS TIMESTAMP) AS end_t, dur_s
                   FROM read_parquet('{(T3 / 'reflux_runs_raw').as_posix()}/*.parquet')
                   WHERE state IN (11, 12)""").df()
runs = runs[~runs.fid.isin(EXCLUDED)]
runs["start_t"], runs["end_t"] = ns(runs.start_t), ns(runs.end_t)


def make_events(min_run, max_gap):
    r = runs[runs.dur_s >= min_run].sort_values(["fid", "state", "start_t"], kind="mergesort").copy()
    if max_gap is None:
        r["ep"] = np.arange(len(r))
    else:
        prev_end = r.groupby(["fid", "state"]).end_t.shift()
        gap = (r.start_t - prev_end).dt.total_seconds().round(3)
        r["ep"] = (gap.isna() | (gap > max_gap)).cumsum()
    return (r.groupby("ep").agg(fid=("fid", "first"), state=("state", "first"), start_t=("start_t", "min"),
                                end_t=("end_t", "max")).reset_index(drop=True))


def ascending_once(ev, window_s=30):
    """Count a minor event followed by a massive onset (minor still running or ended <= window_s before) once."""
    mi = ev[ev.state == 11].sort_values("start_t")
    ma = ev[ev.state == 12].sort_values("start_t")
    j = pd.merge_asof(ma, mi.rename(columns={"start_t": "mi_start", "end_t": "mi_end"})[["fid", "mi_start", "mi_end"]]
                      .sort_values("mi_start"), left_on="start_t", right_on="mi_start", by="fid", direction="backward")
    hit = j.mi_end.notna() & (j.mi_end >= j.start_t - pd.Timedelta(seconds=window_s))
    drop = j.loc[hit, ["fid", "mi_start"]].drop_duplicates()
    keep = mi.merge(drop.rename(columns={"mi_start": "start_t"}), on=["fid", "start_t"], how="left", indicator=True)
    keep = keep[keep._merge == "left_only"].drop(columns="_merge")
    return pd.concat([keep, ma]), hit.mean()


DEFS = {"primary (>= 1.5 s, merge <= 7.5 s), rebuilt": (1.5, 7.5), "raw runs (no drop, no merge)": (0.0, None),
        "merge gap <= 3 s": (1.5, 3.0), "merge gap <= 15 s": (1.5, 15.0), "minimum run >= 3 s": (3.0, 7.5),
        "ascending minor-then-massive counted once": (1.5, 7.5)}

# artefact minutes (removed from numerator and denominator in the day frame)
art = con.sql(f"SELECT right(fid, 3) AS fid, CAST(t AS TIMESTAMP) AS t FROM read_parquet('{(T4 / 'artefact_minute_list.parquet').as_posix()}')").df()
art["t"] = ns(art.t)
art["art"] = True

# hour table: ventilated hours, any RSBI value (as in the paper)
h = con.sql(f"""
    WITH m AS (SELECT right(m.folder_id, 3) AS fid, date_trunc('hour', m.minute_pc) AS hr, m.monitor_s,
                      m.ree_valid_frac, m.rsbi
               FROM read_parquet('{T2.as_posix()}/*.parquet') m
               LEFT JOIN read_parquet('{(T4 / 'artefact_minute_list.parquet').as_posix()}') a
                      ON right(a.fid, 3) = right(m.folder_id, 3) AND a.t = m.minute_pc
               WHERE a.fid IS NULL AND right(m.folder_id, 3) <> '002')
    SELECT fid, hr, sum(monitor_s) / 3600 AS mon_h, avg(ree_valid_frac) AS vent,
           avg(CASE WHEN rsbi > 0 THEN 1.0 ELSE 0.0 END) AS rsbi_frac
    FROM m GROUP BY ALL HAVING sum(monitor_s) >= 1800""").df()
h = h[h.vent >= 0.5].copy()
h["hr"] = ns(h.hr)
h["patient_id"] = h.fid
h["day_cat"] = np.minimum((h.hr - h.groupby("fid").hr.transform("min")).dt.days + 1, 8)
h["rsbi_h"] = (h.rsbi_frac > 0).astype(float)

d7 = fr[fr.full_day & (fr.device_day <= 7)].copy()
d7["dday"] = d7.device_day.astype(float)
early_days = fr[fr.full_day & fr.clinical_day.between(1, LANDMARK_DAY)]
base_rate = None
for name, (mr, mg) in DEFS.items():
    ev = make_events(mr, mg)
    note = ""
    if name.startswith("ascending"):
        ev, share = ascending_once(ev)
        note = f"share of massive events preceded by a minor event within 30 s: {share:.2f}"
    ev["tm"] = ev.start_t.dt.floor("min")
    ev = ev.merge(art.rename(columns={"t": "tm"}), on=["fid", "tm"], how="left")
    ev_ok = ev[ev.art.isna()]
    ev_ok = ev_ok.assign(study_date=(ev_ok.start_t - pd.Timedelta(hours=7)).dt.date.astype(str))
    day_n = ev_ok.groupby(["fid", "study_date"]).size().rename("n_def").reset_index()
    part = f"B definition: {name}"
    add(part, "events (minor / massive)", int((ev.state == 11).sum()), int((ev.state == 12).sum()),
        n=len(ev), note=note)
    # patient rate on full days and its rank agreement with the primary rule
    dd = fr[fr.full_day].merge(day_n, on=["fid", "study_date"], how="left").fillna({"n_def": 0})
    pr = dd.groupby("patient_id").agg(n=("n_def", "sum"), h=("monitored_h", "sum"))
    rate = pr.n / pr.h
    if base_rate is None:
        base_rate = rate
        chk = dd.groupby("patient_id").agg(a=("n_def", "sum"), b=("n_all", "sum"))
        add(part, "check: day counts against the submitted frame (sum rebuilt / sum submitted)",
            chk.a.sum() / chk.b.sum(), n=len(chk))
    add(part, "median patient event rate per monitored hour (full days); Spearman with primary",
        rate.median(), rate.corr(base_rate, method="spearman"), n=len(rate))
    # spontaneous-breathing hours
    eh = ev_ok.assign(hr=ev_ok.start_t.dt.floor("h")).groupby(["fid", "hr"]).size().rename("n").reset_index()
    hh = h.merge(eh, on=["fid", "hr"], how="left").fillna({"n": 0})
    t = glmm(hh, "n", ["rsbi_h", "day_cat:C"], "mon_h")
    add(part, "RR, hours with spontaneous breaths vs other ventilated hours", t.loc["rsbi_h", "RR"],
        t.loc["rsbi_h", "RR_lo"], t.loc["rsbi_h", "RR_hi"], t.loc["rsbi_h", "p"], len(hh))
    # device-day trend, full days 1-7
    dx = d7.merge(day_n, on=["fid", "study_date"], how="left").fillna({"n_def": 0})
    t = glmm(dx, "n_def", ["dday"], "monitored_h")
    add(part, "RR per device day, full days 1-7", t.loc["dday", "RR"], t.loc["dday", "RR_lo"], t.loc["dday", "RR_hi"],
        t.loc["dday", "p"], len(dx))
    # landmark extubation HR with this definition
    ed = early_days.merge(day_n, on=["fid", "study_date"], how="left").fillna({"n_def": 0})
    er = ed.groupby("patient_id").agg(n=("n_def", "sum"), h=("monitored_h", "sum"))
    lx = lm.drop(columns=["reflux"]).merge((er.n / er.h).rename("r").reset_index(), on="patient_id", how="left")
    lx["reflux"] = np.log2(lx.r + 0.25)
    lx = lx.dropna(subset=["reflux"])
    m = CoxPHFitter().fit(lx[["reflux", "apache2", "T", "E"]], "T", "E")
    s = m.summary.loc["reflux"]
    add(part, "landmark extubation HR per doubling, + APACHE II", s["exp(coef)"], s["exp(coef) lower 95%"],
        s["exp(coef) upper 95%"], s["p"], len(lx))

# ======================================================================= C  the rise over device days
mins = con.sql(f"""
    SELECT right(folder_id, 3) AS fid, minute_pc AS t, monitor_s, ree_valid_frac
    FROM read_parquet('{T2.as_posix()}/*.parquet') WHERE right(folder_id, 3) <> '002' AND monitor_s > 0""").df()
mins["t"] = ns(mins.t)
mins = mins.merge(art, on=["fid", "t"], how="left")
mins = mins[mins.art.isna()].drop(columns="art")
mins["vent"] = mins.ree_valid_frac >= 0.5
last_vent = mins[mins.vent].groupby("fid").t.max().rename("t_ext")
mins = mins.merge(last_vent, on="fid", how="left")
post = mins[mins.t > mins.t_ext]
tot_h, post_h = mins.monitor_s.sum() / 3600, post.monitor_s.sum() / 3600
add("C rise", "monitored hours after the last ventilated minute (device extubation) / share of all monitored hours",
    post_h, post_h / tot_h, n=post.fid.nunique(), note="n = patients with any monitored time after extubation")
ph_ = post.groupby("fid").monitor_s.sum() / 3600
add("C rise", "patients with >= 12 monitored hours after extubation", int((ph_ >= 12).sum()), n=len(ph_))

ev7 = con.sql(f"""SELECT right(folder_id, 3) AS fid, CAST(start_t AS TIMESTAMP) AS start_t
                  FROM read_parquet('{(T3 / 'reflux_events_7s').as_posix()}/*.parquet')""").df()
ev7["t"] = ns(ev7.start_t).dt.floor("min")
ev7 = ev7.merge(mins[["fid", "t", "vent"]], on=["fid", "t"], how="inner")
mins["study_date"] = (mins.t - pd.Timedelta(hours=7)).dt.date.astype(str)
ev7["study_date"] = (ev7.t - pd.Timedelta(hours=7)).dt.date.astype(str)
vd = (mins[mins.vent].groupby(["fid", "study_date"]).monitor_s.sum() / 3600).rename("vent_h").reset_index()
vn = ev7[ev7.vent].groupby(["fid", "study_date"]).size().rename("n_vent").reset_index()
dv = (fr[["fid", "patient_id", "study_date", "device_day"]].merge(vd, on=["fid", "study_date"])
      .merge(vn, on=["fid", "study_date"], how="left").fillna({"n_vent": 0}))
dv = dv[(dv.vent_h >= 12) & (dv.device_day <= 7)].copy()
dv["dday"] = dv.device_day.astype(float)


def trend(df, label, y="n_all", off="monitored_h"):
    t = glmm(df, y, ["dday"], off)
    add("C rise: RR per device day, days 1-7", label, t.loc["dday", "RR"], t.loc["dday", "RR_lo"],
        t.loc["dday", "RR_hi"], t.loc["dday", "p"], len(df), note=f"{df.patient_id.nunique()} patients")


trend(d7, "all full days (anchor)")
trend(dv, "ventilated time only (days with >= 12 ventilated monitored hours)", y="n_vent", off="vent_h")
nfull = d7.groupby("patient_id").device_day.nunique()
trend(d7[d7.patient_id.isin(nfull[nfull >= 7].index)], "patients with all 7 full days (fixed composition)")
lastday = fr.groupby("patient_id").device_day.transform("max")
trend(d7[d7.device_day < lastday.loc[d7.index]], "without each patient's last monitored day")
span = fr[fr.full_day].groupby("patient_id").size()
d7["long"] = d7.patient_id.map(span >= span.median()).astype(float)
d7["dday_x_long"] = d7.dday * d7.long
t = glmm(d7, "n_all", ["dday", "long", "dday_x_long"], "monitored_h")
add("C rise: RR per device day, days 1-7", "interaction: monitored >= median full days vs shorter (ratio of slopes)",
    t.loc["dday_x_long", "RR"], t.loc["dday_x_long", "RR_lo"], t.loc["dday_x_long", "RR_hi"],
    t.loc["dday_x_long", "p"], len(d7), note=f"median full days {span.median():.0f}")

# ======================================================================= D  size of the breathing change
v = con.sql(f"""
    SELECT right(folder_id, 3) AS fid, avg(rr_total) AS rr_mean, stddev_samp(rr_total) AS rr_sd,
           avg(mv_exp) AS mv_mean, stddev_samp(mv_exp) AS mv_sd
    FROM read_parquet('{T2.as_posix()}/*.parquet')
    WHERE right(folder_id, 3) <> '002' AND ree_valid_frac >= 0.5 AND rr_total > 0
    GROUP BY 1""").df()
add("D breathing", "respiratory rate (/min) during ventilation: median of patient means; median within-patient SD",
    v.rr_mean.median(), v.rr_sd.median(), n=len(v))
add("D breathing", "minute ventilation (L/min) during ventilation: median of patient means; median within-patient SD",
    v.mv_mean.median(), v.mv_sd.median(), n=int(v.mv_mean.notna().sum()))

# ======================================================================= E  feeding: missing ratios
fd = fr[fr.full_day].copy()
ok = (fd.day_ratio >= 0.5) & (fd.ree > 0) & (fd.delivered_kcal >= 0) & (fd.plan_kcal > 0)
fd["obs"] = (ok & np.isfinite(fd.eff)).astype(float)
fd["dday"] = fd.device_day.astype(float)
w = smf.gee("obs ~ log2_rate + dday", "patient_id", fd, family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable()).fit()
fd["p_obs"] = w.predict(fd)
x = fd[fd.obs == 1].copy()
x["pm"] = x.groupby("patient_id").log2_rate.transform("mean")
x["dev"] = x.log2_rate - x.pm
x["ipw"] = 1 / x.p_obs
for lab, wt in (("unweighted", None), ("inverse-probability-of-observation weighted", "ipw")):
    g = smf.gee("eff ~ dev + pm + C(day_cat)", "patient_id", x, cov_struct=sm.cov_struct.Exchangeable(),
                weights=x[wt] if wt else None).fit()
    add("E feeding: delivered/prescribed, percentage points per doubling of the day's rate (within patients)", lab,
        100 * g.params["dev"], 100 * g.conf_int().loc["dev", 0], 100 * g.conf_int().loc["dev", 1], g.pvalues["dev"],
        len(x), note=f"{int((fd.obs == 0).sum())} full days without a feeding ratio")

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 95)
print(res.drop(columns="note").round(3).to_string(index=False))
print("\nNotes:\n" + "\n".join(f"  {r.part} | {r.item}: {r.note}" for r in res.itertuples() if r.note))
res.round(4).to_csv(OUT / "22_sensitivity.csv", index=False)
print(f"\nWrote {OUT / '22_sensitivity.csv'}")
