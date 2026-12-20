"""MS-2026-017: who is missed? Undiagnosed chronic kidney disease (CKD) by income and race and ethnicity, NHANES 2011-2023.

    python ckd_unaware.py <out_dir> [--boot 200] [--synthetic]

Fixed before any estimate is seen (decisions recorded in the project, 19/12/2026):
- data: public CDC NHANES files, cycles 2011-2012, 2013-2014, 2015-2016, 2017-March 2020 (pre-pandemic) and 2021-2023,
  read from the CDC site; a cycle whose kidney files are missing is listed in T0 and left out;
- adults aged 20 or more, not pregnant, with serum creatinine (BIOPRO LBXSCR) and urine albumin-to-creatinine ratio
  (ALB_CR URDACT);
- CKD (laboratory): eGFR below 60 mL/min/1.73 m2 by the race-free CKD-EPI 2021 creatinine equation, or UACR 30 mg/g or
  more (one measurement; persistence over three months cannot be checked in NHANES, so this is "CKD markers");
- awareness: KIQ022 = 1 ("ever told by a doctor you had weak or failing kidneys"); unaware = CKD and not 1;
- income: family income-to-poverty ratio below 1.3 (low), 1.3 to below 3.5, 3.5 or more (high), not reported;
  race and ethnicity: RIDRETH3 (Mexican American, other Hispanic, non-Hispanic White, Black, Asian, other or multiple);
- weights: the MEC weight of each cycle times its years over the total years; variance by Taylor linearisation with
  strata and PSUs nested in cycle (domain estimation for subgroups);
- H1: among adults with CKD markers, the weighted share unaware differs by income (low against high);
  H2: it differs by race and ethnicity (each group against non-Hispanic White);
  both also adjusted (survey-weighted logistic regression for age, sex, education, insurance, routine place of care,
  diabetes, hypertension, eGFR stage and albuminuria stage; predictive margins);
- H3: a targeted screening rule (diabetes, or hypertension, or age 60 or more, or cardiovascular disease, as in the
  usual guideline risk groups) misses a larger share of adults with CKD markers in some income or race groups
  (sensitivity of the rule by group);
- exploratory: a questionnaire-only screening model (gradient boosting, 5-fold cross-fitting, threshold set at 80
  percent weighted sensitivity overall) and its miss rate (false-negative rate) by income and race, with PSU
  bootstrap intervals (no refit);
- sensitivity: eGFR below 60 only; UACR 30 or more only; 2011-2020 only (before the pandemic cycle).
Only aggregated numbers are written.
"""
import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
SEED = 20261219
CYCLES = {  # cycle: (first year, years, suffix, weight)
    "2011-2012": (2011, 2, "_G", "WTMEC2YR"), "2013-2014": (2013, 2, "_H", "WTMEC2YR"),
    "2015-2016": (2015, 2, "_I", "WTMEC2YR"), "2017-2020": (2017, 3.2, "P", "WTMECPRP"),
    "2021-2023": (2021, 2, "_L", "WTMEC2YR")}
BP_OSC = {"2017-2020", "2021-2023"}
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian", 7: "Other or multiple"}
LOG = None


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n")
        LOG.flush()


# ------------------------------------------------------------------ data
def stem(cycle, name):
    suf = CYCLES[cycle][2]
    return f"P_{name}" if suf == "P" else name + suf


def fetch(cycle, name):
    y = CYCLES[cycle][0]
    f = stem(cycle, name)
    for u in (f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}.xpt",
              f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}.XPT",
              f"https://wwwn.cdc.gov/Nchs/Nhanes/{cycle}/{f}.XPT"):
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as r:
                    raw = r.read()
                if raw[:6] == b"HEADER":
                    return pd.read_sas(io.BytesIO(raw), format="xport", encoding="latin-1")
                break
            except Exception:  # noqa: BLE001 - retry, then the next form of the address
                time.sleep(2)
    log("MISSING", cycle, f)
    return pd.DataFrame({"SEQN": []})


def cycle_data(cycle):
    _, years, _, wcol = CYCLES[cycle]
    demo = fetch(cycle, "DEMO")
    if demo.empty:
        return None
    d = pd.DataFrame({"SEQN": demo.SEQN, "age": demo.RIDAGEYR, "sex": demo.RIAGENDR, "preg": demo.get("RIDEXPRG"),
                      "pir": demo.INDFMPIR, "edu": demo.get("DMDEDUC2"), "race3": demo.get("RIDRETH3"),
                      "w": demo.get(wcol), "strata": demo.SDMVSTRA, "psu": demo.SDMVPSU})
    files = (("BIOPRO", ["LBXSCR"]), ("ALB_CR", ["URDACT"]), ("KIQ_U", ["KIQ022"]), ("DIQ", ["DIQ010"]),
             ("GHB", ["LBXGH"]), ("BPQ", ["BPQ020", "BPQ050A"]), ("MCQ", ["MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]),
             ("HIQ", ["HIQ011"]), ("HUQ", ["HUQ030"]), ("BMX", ["BMXBMI"]), ("SMQ", ["SMQ020"]))
    for name, cols in files:
        t = fetch(cycle, name)
        keep = ["SEQN"] + [c for c in cols if c in t]
        d = d.merge(t[keep], on="SEQN", how="left")
    bp = fetch(cycle, "BPXO" if cycle in BP_OSC else "BPX")
    sc = [c for c in bp if c.startswith("BPXOSY" if cycle in BP_OSC else "BPXSY")]
    dc = [c for c in bp if c.startswith("BPXODI" if cycle in BP_OSC else "BPXDI")]
    if sc:
        d = d.merge(pd.DataFrame({"SEQN": bp.SEQN, "sbp": bp[sc].mean(axis=1), "dbp": bp[dc].replace(0, np.nan).mean(axis=1)}),
                    on="SEQN", how="left")
    d["cycle"], d["years"] = cycle, years
    return d


def egfr_ckdepi2021(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def prepare(d, cycles_used):
    flow = []
    for c in cycles_used:
        x = d[d.cycle == c]
        a = x[x.age >= 20]
        b = a[~(a.preg == 1)]
        e = b[b.LBXSCR.notna() & b.URDACT.notna() & b.w.gt(0)]
        flow.append({"cycle": c, "participants": len(x), "adults_20plus": len(a), "not_pregnant": len(b), "with_kidney_labs": len(e)})
    d = d[(d.age >= 20) & ~(d.preg == 1) & d.LBXSCR.notna() & d.URDACT.notna() & d.w.gt(0)].copy()
    total = sum(CYCLES[c][1] for c in cycles_used)
    d["w"] = d.w * d.years / total
    female = d.sex == 2
    d["egfr"] = egfr_ckdepi2021(d.LBXSCR.to_numpy(), d.age.to_numpy(), female.to_numpy())
    d["low_egfr"] = (d.egfr < 60).astype(int)
    d["alb"] = (d.URDACT >= 30).astype(int)
    d["ckd"] = ((d.low_egfr == 1) | (d.alb == 1)).astype(int)
    d["aware"] = (d.KIQ022 == 1).astype(int)
    d["unaware"] = ((d.ckd == 1) & (d.aware == 0)).astype(int)
    d["inc"] = pd.cut(d.pir, [-np.inf, 1.3, 3.5, np.inf], right=False, labels=["low", "middle", "high"]).astype(str)
    d.loc[d.pir.isna(), "inc"] = "not reported"
    d["race"] = d.race3.map(RACE).fillna("Other or multiple")
    d["diab"] = ((d.DIQ010 == 1) | (d.LBXGH >= 6.5)).astype(int)
    d["htn"] = ((d.BPQ020 == 1) | (d.sbp >= 140) | (d.dbp >= 90)).astype(int)
    d["cvd"] = d[[c for c in ("MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F") if c in d]].eq(1).any(axis=1).astype(int)
    d["age60"] = (d.age >= 60).astype(int)
    d["rule"] = ((d.diab == 1) | (d.htn == 1) | (d.age60 == 1) | (d.cvd == 1)).astype(int)
    d["edu_c"] = d.edu.where(d.edu.isin([1, 2, 3, 4, 5]), 0).fillna(0).astype(int)
    d["ins"] = d.HIQ011.where(d.HIQ011.isin([1, 2]), 0).fillna(0).astype(int)
    d["care"] = d.HUQ030.where(d.HUQ030.isin([1, 2, 3]), 0).fillna(0).astype(int)
    d["age_g"] = pd.cut(d.age, [20, 40, 60, 70, 81], right=False, labels=["20-39", "40-59", "60-69", "70+"]).astype(str)
    d["stage_g"] = pd.cut(d.egfr, [-np.inf, 30, 45, 60, 90, np.inf], right=False, labels=["G4-5", "G3b", "G3a", "G2", "G1"]).astype(str)
    d["stage_a"] = pd.cut(d.URDACT, [-np.inf, 30, 300, np.inf], right=False, labels=["A1", "A2", "A3"]).astype(str)
    d["st"] = d.cycle + ":" + d.strata.astype(str)
    d["psu_id"] = d.st + ":" + d.psu.astype(str)
    return d.reset_index(drop=True), pd.DataFrame(flow)


# ------------------------------------------------------------------ survey estimation
def lin_var(z, d):
    """Taylor linearisation: variance of a total of z (z already weighted and centred) with strata and PSUs."""
    t = pd.DataFrame({"z": z, "st": d.st.to_numpy(), "psu": d.psu_id.to_numpy()}).groupby(["st", "psu"])["z"].sum().reset_index()
    v = 0.0
    for _, g in t.groupby("st"):
        n = len(g)
        if n > 1:
            v += n / (n - 1) * ((g.z - g.z.mean()) ** 2).sum()
    return v


def prop(y, dom, d):
    """Weighted share of y within the domain dom, with its linearisation standard error."""
    w = d.w.to_numpy() * dom
    W = w.sum()
    if W <= 0:
        return np.nan, np.nan, 0
    p = (w * y).sum() / W
    se = np.sqrt(lin_var(w * (y - p) / W, d))
    return p, se, int(dom.sum())


def row(label, y, dom, d, **extra):
    p, se, n = prop(y, dom, d)
    return {**extra, "group": label, "n_unweighted": n, "share": p, "se": se, "low": p - 1.96 * se, "high": p + 1.96 * se}


def diff(y, dom_a, dom_b, d):
    """Difference of two domain shares with the linearisation SE of the difference (same design)."""
    pa, _, _ = prop(y, dom_a, d)
    pb, _, _ = prop(y, dom_b, d)
    wa, wb = d.w.to_numpy() * dom_a, d.w.to_numpy() * dom_b
    z = wa * (y - pa) / wa.sum() - wb * (y - pb) / wb.sum()
    se = np.sqrt(lin_var(z, d))
    from scipy.stats import norm
    return pa - pb, se, 2 * (1 - norm.cdf(abs(pa - pb) / se)) if se > 0 else np.nan


GROUPS = [("income", "inc", ["low", "middle", "high", "not reported"], "high"),
          ("race and ethnicity", "race", list(RACE.values()), "NH White")]


def shares_by_group(d, y, dom_all, what):
    rows = [row("all adults", y, dom_all, d, measure=what, factor="all")]
    for fname, col, levels, ref in GROUPS:
        for lv in levels:
            r = row(lv, y, dom_all & (d[col] == lv).to_numpy(), d, measure=what, factor=fname)
            if lv != ref:
                df_, se, p = diff(y, dom_all & (d[col] == lv).to_numpy(), dom_all & (d[col] == ref).to_numpy(), d)
                r.update({"diff_vs_ref": df_, "diff_low": df_ - 1.96 * se, "diff_high": df_ + 1.96 * se, "p": p, "reference": ref})
            rows.append(r)
    return rows


def adjusted(d, ckd, label):
    """Survey-weighted logistic regression of unaware among adults with CKD markers; cluster-robust SE by PSU;
    predictive margins by income and race with delta-method-free bootstrap-free SE from the model (recycled predictions)."""
    import statsmodels.api as sm
    x = d[ckd == 1].copy()
    cat = ["inc", "race", "age_g", "sex", "edu_c", "ins", "care", "diab", "htn", "stage_g", "stage_a", "cycle"]
    X = pd.get_dummies(x[cat].astype(str), drop_first=False)
    base = {"inc": "inc_high", "race": "race_NH White", "age_g": "age_g_20-39", "sex": "sex_1.0", "edu_c": None,
            "ins": None, "care": None, "diab": "diab_0", "htn": "htn_0", "stage_g": "stage_g_G1", "stage_a": "stage_a_A1", "cycle": None}
    drop = []
    for c in cat:
        cols = [k for k in X.columns if k.startswith(c + "_")]
        ref = base[c] if base[c] in cols else (cols[0] if cols else None)
        if ref:
            drop.append(ref)
    X = sm.add_constant(X.drop(columns=drop).astype(float))
    y = x.unaware.to_numpy()
    w = x.w.to_numpy() / x.w.mean()
    fit = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.psu_id)[0]})
    out = []
    for k, v in fit.params.items():
        if k.startswith(("inc_", "race_")):
            se = fit.bse[k]
            out.append({"model": label, "term": k, "OR": np.exp(v), "low": np.exp(v - 1.96 * se), "high": np.exp(v + 1.96 * se), "p": fit.pvalues[k]})
    # predictive margins (recycled predictions)
    marg = []
    for fname, col, levels, _ in GROUPS:
        for lv in levels:
            Z = X.copy()
            for k in [c for c in Z.columns if c.startswith(col + "_")]:
                Z[k] = 1.0 if k == f"{col}_{lv}" else 0.0
            marg.append({"model": label, "factor": fname, "group": lv, "adjusted_share_unaware": np.average(fit.predict(Z), weights=w)})
    return pd.DataFrame(out), pd.DataFrame(marg)


def screening_model(d, boot, rng):
    """Exploratory: questionnaire-only model for CKD markers; miss rate (FNR) by group at 80 percent overall sensitivity."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    feats = ["age", "sex", "edu_c", "ins", "care", "diab", "htn", "cvd", "BMXBMI", "SMQ020"]
    X = d[feats].astype(float).to_numpy()
    y = d.ckd.to_numpy()
    w = d.w.to_numpy()
    psu = d.psu_id.to_numpy()
    u = np.unique(psu)
    fold_of = dict(zip(u, rng.integers(0, 5, len(u))))
    fold = np.array([fold_of[p] for p in psu])
    score = np.zeros(len(d))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED + k)
        m.fit(X[tr], y[tr], sample_weight=w[tr] / w[tr].mean())
        score[te] = m.predict_proba(X[te])[:, 1]
    pos = y == 1
    o = np.argsort(-score[pos])
    cw = np.cumsum(w[pos][o]) / w[pos].sum()
    thr = score[pos][o][np.searchsorted(cw, 0.80)]
    flag = (score >= thr).astype(int)
    miss = ((flag == 0) & pos).astype(int)
    rows = []
    groups = [("all", np.ones(len(d), bool))] + [(f"{fn}: {lv}", (d[c] == lv).to_numpy()) for fn, c, lvs, _ in GROUPS for lv in lvs]
    # PSU bootstrap within strata (no refit)
    st = d.st.to_numpy()
    strata = {s: np.unique(psu[st == s]) for s in np.unique(st)}
    reps = []
    for _ in range(boot):
        mult = {}
        for s, ps in strata.items():
            draw = rng.choice(ps, len(ps))
            for p_ in ps:
                mult[p_] = 0
            for p_ in draw:
                mult[p_] += 1
        reps.append(np.array([mult[p_] for p_ in psu], float))
    for g, m in groups:
        dom = m & pos
        if dom.sum() < 30:
            continue
        est = (w * miss * dom).sum() / (w * dom).sum()
        bs = [((w * r) * miss * dom).sum() / max((w * r * dom).sum(), 1e-12) for r in reps]
        rows.append({"group": g, "n_with_ckd": int(dom.sum()), "miss_rate": est, "low": np.percentile(bs, 2.5), "high": np.percentile(bs, 97.5)})
    return pd.DataFrame(rows), float(thr)


# ------------------------------------------------------------------ synthetic data for testing
def synthetic(rng, n=6000):
    parts = []
    for c in CYCLES:
        x = pd.DataFrame({"SEQN": np.arange(n), "age": rng.integers(20, 81, n), "sex": rng.integers(1, 3, n),
                          "preg": np.where(rng.random(n) < 0.01, 1, 2), "pir": np.where(rng.random(n) < 0.08, np.nan, rng.uniform(0, 5, n)),
                          "edu": rng.integers(1, 6, n), "race3": rng.choice([1, 2, 3, 4, 6, 7], n), "w": rng.uniform(1e3, 5e4, n),
                          "strata": rng.integers(1, 16, n), "psu": rng.integers(1, 3, n), "LBXSCR": rng.lognormal(-0.1, 0.35, n),
                          "URDACT": rng.lognormal(2.2, 1.2, n), "DIQ010": rng.choice([1, 2], n, p=[.12, .88]), "LBXGH": rng.normal(5.6, .7, n),
                          "BPQ020": rng.choice([1, 2], n, p=[.35, .65]), "MCQ160B": rng.choice([1, 2], n, p=[.04, .96]),
                          "HIQ011": rng.choice([1, 2], n, p=[.85, .15]), "HUQ030": rng.choice([1, 2, 3], n), "BMXBMI": rng.normal(29, 6, n),
                          "SMQ020": rng.choice([1, 2], n), "sbp": rng.normal(125, 18, n), "dbp": rng.normal(72, 11, n)})
        low = (x.pir < 1.3).astype(float)
        x["KIQ022"] = np.where(rng.random(n) < 0.12 - 0.06 * low, 1, 2)        # planted: lower awareness at low income
        x["cycle"], x["years"] = c, CYCLES[c][1]
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ main
def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    LOG = open(out / "run_log.txt", "a", encoding="utf-8")
    rng = np.random.default_rng(SEED)
    if a.synthetic:
        raw = synthetic(rng)
    else:
        parts = []
        for c in CYCLES:
            x = cycle_data(c)
            if x is None or "LBXSCR" not in x or "URDACT" not in x or "KIQ022" not in x or x.LBXSCR.notna().sum() == 0:
                log("cycle left out (kidney files missing):", c)
                continue
            parts.append(x)
            log("cycle", c, "rows", len(x))
        raw = pd.concat(parts, ignore_index=True)
    used = list(dict.fromkeys(raw.cycle))
    d, flow = prepare(raw, used)
    flow.to_csv(tab / "T0_flow.csv", index=False)
    log("analysed", len(d), "CKD markers", round(np.average(d.ckd, weights=d.w), 4), "unaware among CKD",
        round(np.average(1 - d.aware[d.ckd == 1], weights=d.w[d.ckd == 1]), 4))
    allm = np.ones(len(d), bool)
    ckd = d.ckd.to_numpy() == 1

    # T1 characteristics by CKD and awareness
    t1 = []
    for lab, dom in (("all adults", allm), ("CKD markers", ckd), ("CKD, aware", ckd & (d.aware == 1).to_numpy()),
                     ("CKD, unaware", ckd & (d.aware == 0).to_numpy())):
        r = {"group": lab, "n_unweighted": int(dom.sum())}
        for v in ("diab", "htn", "cvd", "age60", "low_egfr", "alb"):
            r[v] = prop(d[v].to_numpy(), dom, d)[0]
        for lv in ("low", "middle", "high", "not reported"):
            r["inc_" + lv] = prop((d.inc == lv).to_numpy().astype(int), dom, d)[0]
        for lv in RACE.values():
            r["race_" + lv] = prop((d.race == lv).to_numpy().astype(int), dom, d)[0]
        r["mean_age"] = np.average(d.age[dom], weights=d.w[dom])
        t1.append(r)
    pd.DataFrame(t1).to_csv(tab / "T1_characteristics.csv", index=False)

    # T2 prevalence of CKD markers and share unaware among CKD, by group (H1, H2 unadjusted)
    rows = shares_by_group(d, d.ckd.to_numpy(), allm, "CKD markers among all adults")
    rows += shares_by_group(d, 1 - d.aware.to_numpy(), ckd, "unaware among adults with CKD markers")
    rows += shares_by_group(d, d.unaware.to_numpy(), allm, "undiagnosed CKD among all adults")
    pd.DataFrame(rows).to_csv(tab / "T2_shares_by_group.csv", index=False)

    # T3 adjusted (H1, H2)
    ors, marg = adjusted(d, d.ckd.to_numpy(), "main")
    ors.to_csv(tab / "T3_adjusted_odds_ratios.csv", index=False)
    marg.to_csv(tab / "T3b_predictive_margins.csv", index=False)

    # T4 targeted screening rule: sensitivity among CKD, by group (H3)
    rows = shares_by_group(d, d.rule.to_numpy(), ckd, "covered by the targeted rule among adults with CKD markers")
    rows += shares_by_group(d, d.rule.to_numpy(), ckd & (d.aware == 0).to_numpy(), "covered by the targeted rule among unaware adults with CKD markers")
    pd.DataFrame(rows).to_csv(tab / "T4_targeted_rule_coverage.csv", index=False)

    # T5 stage make-up of unaware CKD
    t5 = []
    for col in ("stage_g", "stage_a"):
        for lv in sorted(d[col].unique()):
            t5.append(row(f"{col} {lv}", (d[col] == lv).to_numpy().astype(int), ckd & (d.aware == 0).to_numpy(), d, measure="stage among unaware CKD"))
            t5.append(row(f"{col} {lv}", 1 - d.aware.to_numpy(), ckd & (d[col] == lv).to_numpy(), d, measure="unaware within stage"))
    pd.DataFrame(t5).to_csv(tab / "T5_stages.csv", index=False)

    # T6 exploratory screening model
    t6, thr = screening_model(d, a.boot, rng)
    t6.to_csv(tab / "T6_model_miss_rate_by_group.csv", index=False)

    # S1 sensitivity definitions and periods
    s1 = []
    for lab, yv, dom in (("eGFR below 60 only", None, d.low_egfr.to_numpy() == 1), ("UACR 30 or more only", None, d.alb.to_numpy() == 1),
                         ("2011-2020 only", None, ckd & (d.cycle != "2021-2023").to_numpy())):
        for r in shares_by_group(d, 1 - d.aware.to_numpy(), dom, "unaware"):
            r["definition"] = lab
            s1.append(r)
    pd.DataFrame(s1).to_csv(tab / "S1_sensitivity.csv", index=False)
    # S2 by cycle
    pd.DataFrame([row(c, 1 - d.aware.to_numpy(), ckd & (d.cycle == c).to_numpy(), d, measure="unaware among CKD") for c in used]).to_csv(
        tab / "S2_by_cycle.csv", index=False)
    (tab / "T0_run.json").write_text(json.dumps({"seed": SEED, "boot": a.boot, "cycles": used, "rows": int(len(d)),
                                                 "model_threshold": thr, "minutes": round((time.time() - T0) / 60, 1)}, indent=1))
    log("DONE", round((time.time() - T0) / 60, 1), "min")


if __name__ == "__main__":
    main()
