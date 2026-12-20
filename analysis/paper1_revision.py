"""Paper 1, revision analyses of the fixed-length runs (Section 5.10 and Tables S11a-h).

Reads the per-image results of every fixed-length run (folders with summary.json, per_image.csv and per_image_last.csv),
the early-stopped runs needed for the protocol contrasts, and difficulty.csv (for the frames with a blank reference mask),
and writes the numbers of Section 5.10 (s8b.json) and the rows of Tables S11a-h (s11_rows.json).

    python -m analysis.paper1_revision --fl results_sensitivity results_revision_c0 results_revision_c1 results_revision_c2 \
        --es results results_revision_c2 --difficulty analysis_p1/difficulty.csv --out analysis_p1

Image-level paired tests (Wilcoxon signed-rank, sign-flip permutation test of the mean, percentile bootstrap) follow
analysis/common.py and Table 3; run-level tests are Welch t-tests and exact permutation tests on per-run pooled means.
"""

import re, json, glob, os, math, numpy as np, pandas as pd
from itertools import combinations
from scipy import stats
import statsmodels.formula.api as smf

SEEN, UNSEEN = ["Kvasir", "CVC-ClinicDB"], ["CVC-ColonDB", "ETIS", "CVC-300"]
POLYPGEN = [f"PolypGen-C{k}" for k in range(1, 7)]
PRANET = SEEN + UNSEEN
GROUPS = {"Seen": SEEN, "Unseen": UNSEEN, "BKAI-IGH": ["BKAI-IGH"], "PolypGen": POLYPGEN}
RXFL = re.compile(r"^p1_polyp_mitb2_phd(?:_(ffe|afg_cs_full|afg_cs|se|fca))?(?:_glr(\d+))?_s(\d)_fix80$")
RXES = re.compile(r"^p1_polyp_mitb2_phd(?:_(afg_cs_full|afg_cs|ffe|se|fca))?_s(\d)$")
BLANK = set()  # filled by set_blank() from difficulty.csv (frames with a blank reference mask)

def set_blank(difficulty_csv):
    global BLANK
    _diff = pd.read_csv(difficulty_csv, dtype={"image_id": str})
    BLANK = set(zip(_diff.loc[_diff.area_frac <= 0, "subset"].astype(str), _diff.loc[_diff.area_frac <= 0, "image_id"].astype(str)))
GC = [f"g_mean_s{k}" for k in range(1, 5)]; GA = [f"g_abs_s{k}" for k in range(1, 5)]

def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0; m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
def bootstrap_ci(diff, n=10000, seed=0, alpha=0.05):
    diff = np.asarray(diff, float); diff = diff[~np.isnan(diff)]
    means = np.random.default_rng(seed).choice(diff, size=(n, len(diff)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
def paired_test(a, b):
    d = np.asarray(b, float) - np.asarray(a, float); d = d[~np.isnan(d)]; nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz)); wp, wn = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return {"n": len(d), "p": float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue), "r_rb": float((wp - wn) / (wp + wn))}
def signflip_p(d, n=10000, seed=1):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; obs = abs(d.mean()); rng = np.random.default_rng(seed); cnt = done = 0
    while done < n:
        k = min(2000, n - done); s = rng.choice(np.array([-1.0, 1.0]), size=(k, len(d)))
        cnt += int((np.abs((s * d).mean(1)) >= obs - 1e-15).sum()); done += k
    return (cnt + 1) / (n + 1)
def hodges_lehmann(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2))
def _blankfree(x):
    keep = ~np.fromiter(((s, i) in BLANK for s, i in zip(x.subset.astype(str), x.image_id.astype(str))), bool, count=len(x))
    return x[keep].copy()
def load_runs(roots, rx, es=False):
    seen = {}
    for root in roots:
        for summ in sorted(glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)):
            s = json.load(open(summ)); m = rx.match(s["run"])
            if not m or s["run"] in seen: continue
            cfg = (m.group(1) or "none") + ("" if es or not m.group(2) else f"_glr{m.group(2)}")
            seen[s["run"]] = dict(dir=os.path.dirname(summ), cfg=cfg, seed=int(m.group(2) if es else m.group(3)),
                                  best_epoch=s["best_epoch"] + 1, epochs=s["epochs_run"], h=s["train_seconds"] / 3600)
    runs = pd.DataFrame([{"run": k, **v} for k, v in seen.items()]).sort_values(["cfg", "seed"]).reset_index(drop=True)
    per = {}
    for sel, fn in ((("best", "per_image.csv"),) if es else (("best", "per_image.csv"), ("last", "per_image_last.csv"))):
        L = []
        for r in runs.itertuples():
            d = pd.read_csv(os.path.join(r.dir, fn), dtype={"image_id": str}); d["cfg"] = r.cfg; d["seed"] = r.seed; d["run"] = r.run; L.append(d)
        per[sel] = _blankfree(pd.concat(L, ignore_index=True))
    return runs, per
def compare(perw, c, ref="none", seeds=None):
    if seeds is None: seeds = sorted(set(perw[perw.cfg == c].seed) & set(perw[perw.cfg == ref].seed))
    d = perw[perw.cfg.isin([c, ref]) & perw.seed.isin(seeds)]
    W = d.groupby(["cfg", "subset", "image_id"]).dice.mean().reset_index().pivot_table(index=["subset", "image_id"], columns="cfg", values="dice").reset_index()
    rows = []
    for g, members in GROUPS.items():
        w = W[W.subset.isin(members)].dropna(subset=[c, ref]); dd = (w[c] - w[ref]).values
        t = paired_test(w[ref].values, w[c].values); lo, hi = bootstrap_ci(dd)
        rows.append(dict(config=c, ref=ref, seeds=len(seeds), group=g, n=len(dd), delta=100 * dd.mean(), lo=100 * lo, hi=100 * hi,
                         median=100 * np.median(dd), hl=100 * hodges_lehmann(dd), better=100 * np.mean(dd > 1e-9), worse=100 * np.mean(dd < -1e-9),
                         r_rb=t["r_rb"], p_w=t["p"], p_mean=signflip_p(dd)))
    return rows
def family(perw, cfgs, ref="none"):
    f = pd.DataFrame(sum((compare(perw, c, ref) for c in cfgs if c in set(perw.cfg)), []))
    if len(f): f["p_w_holm"] = holm(f.p_w.values); f["p_mean_holm"] = holm(f.p_mean.values)
    return f
def run_groups(perw):
    rows = []
    for (cfg, seed, run), g in perw.groupby(["cfg", "seed", "run"]):
        rows.append({"cfg": cfg, "seed": seed, "run": run, **{gn: g.loc[g.subset.isin(m), "dice"].mean() for gn, m in GROUPS.items()}})
    return pd.DataFrame(rows)
def run_groups_setmean(perw):
    rows = []
    for (cfg, seed, run), g in perw.groupby(["cfg", "seed", "run"]):
        rows.append({"cfg": cfg, "seed": seed, "run": run, **{gn: g[g.subset.isin(m)].groupby("subset").dice.mean().mean() for gn, m in GROUPS.items()}})
    return pd.DataFrame(rows)
def perm_p(x, y):
    a = np.r_[x, y]; n = len(x); obs = abs(np.mean(x) - np.mean(y)); cnt = tot = 0
    for idx in combinations(range(len(a)), n):
        m = np.zeros(len(a), bool); m[list(idx)] = True; cnt += abs(a[m].mean() - a[~m].mean()) >= obs - 1e-12; tot += 1
    return cnt / tot, 2 / math.comb(len(a), n)
def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    d = x.mean() - y.mean(); se = math.sqrt(vx + vy); df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tq = stats.t.ppf(0.975, df); return d, d - tq * se, d + tq * se, float(2 * stats.t.sf(abs(d / se), df))
def runlevel(RG, cfgs, ref="none"):
    rows = []
    for c in cfgs:
        if c not in set(RG.cfg): continue
        for g in GROUPS:
            x = 100 * RG.loc[RG.cfg == c, g].values; y = 100 * RG.loc[RG.cfg == ref, g].values
            d, lo, hi, pw = welch(x, y); pp, pmin = perm_p(x, y)
            rows.append(dict(config=c, group=g, n_c=len(x), n_ref=len(y), delta_run=d, lo_run=lo, hi_run=hi, p_welch=pw, p_perm=pp, p_perm_min=pmin))
    return pd.DataFrame(rows)


def perm_p(x, y):
    a = np.r_[x, y]; n = len(x); obs = abs(np.mean(x) - np.mean(y)); cnt = tot = 0
    for idx in combinations(range(len(a)), n):
        m = np.zeros(len(a), bool); m[list(idx)] = True; cnt += abs(a[m].mean() - a[~m].mean()) >= obs - 1e-12; tot += 1
    return cnt / tot, (2 if len(x) == len(y) else 1) / math.comb(len(a), n)

def stage_b(runsFL, perFL, runsES, perES):
    out = {}
    pre = ["ffe", "afg_cs"]
    rev_cfgs = [c for c in ["se", "fca", "afg_cs_full", "ffe_glr100"] if c in set(runsFL.cfg)]
    out["fam"] = {sel: family(perFL[sel], pre) for sel in ("last", "best")}
    out["famrev"] = {sel: family(perFL[sel], rev_cfgs) for sel in ("last", "best")} if rev_cfgs else {}
    ctr = []
    for c, ref in [("afg_cs", "afg_cs_full"), ("afg_cs", "se"), ("afg_cs", "fca"), ("ffe_glr100", "ffe")]:
        if {c, ref} <= set(runsFL.cfg): ctr += compare(perFL["last"], c, ref)
    out["ctr"] = pd.DataFrame(ctr)
    if len(out["ctr"]): out["ctr"]["p_w_holm"] = holm(out["ctr"].p_w.values); out["ctr"]["p_mean_holm"] = holm(out["ctr"].p_mean.values)
    out["RG"] = {sel: run_groups(perFL[sel]) for sel in ("last", "best")}
    out["RL"] = {sel: runlevel(out["RG"][sel], pre + rev_cfgs) for sel in ("last", "best")}
    for sel in ("last", "best"):
        if len(out["RL"][sel]): out["RL"][sel]["p_welch_holm"] = holm(out["RL"][sel].p_welch.values); out["RL"][sel]["p_perm_holm"] = holm(out["RL"][sel].p_perm.values)
    # protocol contrast (early stopping vs fixed length) for AFG-CS and, where both protocols exist, for other configurations
    out["proto_run"], out["proto_img"] = {}, {}
    for c in ("afg_cs", "se", "afg_cs_full"):
        if c not in set(runsES.cfg) or c not in set(runsFL.cfg): continue
        RE = run_groups(perES["best"][perES["best"].cfg.isin(["none", c])]); RE["proto"] = "es"
        RF = out["RG"]["last"][out["RG"]["last"].cfg.isin(["none", c])].copy(); RF["proto"] = "fl"
        both = pd.concat([RE, RF], ignore_index=True); both["y"] = 100 * both.Unseen
        fit = smf.ols(f"y ~ C(cfg, Treatment('none')) * C(proto, Treatment('es'))", data=both).fit()
        term = [t for t in fit.params.index if ":" in t][0]; lo_, hi_ = fit.conf_int().loc[term]
        out["proto_run"][c] = dict(est=fit.params[term], lo=lo_, hi=hi_, p=fit.pvalues[term], n_es=int((both.proto == "es").sum()), n_fl=int((both.proto == "fl").sum()))
        def delta_img(perw, seeds):
            d = perw[perw.cfg.isin(["none", c]) & perw.seed.isin(seeds) & perw.subset.isin(UNSEEN)]
            W = d.groupby(["cfg", "subset", "image_id"]).dice.mean().unstack(0); return 100 * (W[c] - W["none"])
        sE = sorted(set(perES["best"][perES["best"].cfg == c].seed) & set(perES["best"][perES["best"].cfg == "none"].seed))
        sF = sorted(set(perFL["last"][perFL["last"].cfg == c].seed) & set(perFL["last"][perFL["last"].cfg == "none"].seed))
        di = (delta_img(perFL["last"], sF) - delta_img(perES["best"], sE)).dropna(); lo, hi = bootstrap_ci(di.values)
        out["proto_img"][c] = dict(n=len(di), red=di.mean(), lo=lo, hi=hi, p_mean=signflip_p(di.values), p_w=float(stats.wilcoxon(di.values).pvalue), seeds_fl=len(sF), seeds_es=len(sE))
    gates = {}
    for c in ("afg_cs", "afg_cs_full"):
        d = perFL["last"][perFL["last"].cfg == c]
        if not len(d): continue
        gi = d.groupby(["subset", "image_id"])[GC + GA].mean()
        gates[c] = {"seeds": int(d.seed.nunique()), "stages": {k: dict(mean=gi[f"g_mean_s{k}"].mean(), abs=gi[f"g_abs_s{k}"].mean(),
                    neg_share=((gi[f"g_abs_s{k}"] - gi[f"g_mean_s{k}"]) / 2).mean() / gi[f"g_abs_s{k}"].mean(), img_neg=(gi[f"g_mean_s{k}"] < 0).mean()) for k in range(1, 5)},
                    "per_seed": {k: d.groupby("seed")[f"g_mean_s{k}"].mean().round(4).tolist() for k in range(1, 5)}}
    out["gates"] = gates
    out["gains"] = {c: perFL["last"][perFL["last"].cfg == c].groupby("seed")[GC].mean() for c in ("ffe", "ffe_glr100") if c in set(perFL["last"].cfg)}
    out["soft"] = {sel: perFL[sel][perFL[sel].subset.isin(PRANET)].groupby(["cfg", "run"])[["wfm", "mae"]].mean().groupby("cfg").agg(["mean", "std"]) for sel in ("last", "best")}
    out["setmean"] = {sel: run_groups_setmean(perFL[sel]) for sel in ("last", "best")}
    return out


MINUS = "\u2212"
def num(x, d=2, plus=False):
    if x is None or (isinstance(x, float) and math.isnan(x)): return "–"
    return (f"{x:+.{d}f}" if plus else f"{x:.{d}f}").replace("-", MINUS)
def pfmt(p):
    if p is None or (isinstance(p, float) and math.isnan(p)): return "–"
    if p < 0.001: return "< 0.001"
    if p >= 0.995: return "1.00"
    return f"{p:.3f}" if round(p, 3) < 0.1 else f"{p:.2f}"
def z(t): return "0.00" if t in ("+0.00", MINUS + "0.00", "-0.00", "+" + MINUS + "0.00") else t
def pentry(r, hcol="p_w_holm"):
    return {"n": f"{int(r['n']):,}", "d": z(num(r["delta"], 2)), "lo": z(num(r["lo"], 2)), "hi": z(num(r["hi"], 2)),
            "ci": f"{z(num(r['lo'], 2))} to {z(num(r['hi'], 2))}", "r": z(num(r["r_rb"], 2)), "p": pfmt(r["p_w"]), "ph": pfmt(r[hcol]),
            "draw": round(float(r["delta"]), 4), "loraw": round(float(r["lo"]), 3), "hiraw": round(float(r["hi"]), 3), "rraw": round(float(r["r_rb"]), 4),
            "praw": float(r["p_w"]), "phraw": float(r[hcol]), "med": z(num(r["median"], 2, plus=True)), "imp": f"{r['better']:.0f}", "wor": f"{r['worse']:.0f}",
            "seeds": int(r["seeds"]), "pm": pfmt(r["p_mean_holm"]), "pmu": pfmt(r["p_mean"]), "pmraw": float(r["p_mean_holm"]), "pmuraw": float(r["p_mean"]),
            "hl": z(num(r["hl"], 2, plus=True))}
def format_s8b(SB, runsFL, source):
    o = {"runs": {}, "paired": {}, "pairedrev": {}, "dice": {}, "dicem": {}, "ctr": {}, "rl": {}, "source": source}
    for cfg, g in runsFL.groupby("cfg"):
        o["runs"][cfg] = {"seeds": [int(x) for x in g.seed], "best": [int(x) for x in g.best_epoch], "ran": [int(x) for x in g.epochs], "h": f"{g.h.sum():.2f}"}
    o["n"] = int(len(runsFL)); o["h"] = f"{runsFL.h.sum():.1f}"; o["all80"] = bool((runsFL.epochs >= 80).all())
    for sel in ("last", "best"):
        for r in SB["fam"][sel].to_dict("records"): o["paired"].setdefault(sel, {}).setdefault(r["config"], {})[r["group"]] = pentry(r)
        if SB["famrev"]:
            for r in SB["famrev"][sel].to_dict("records"): o["pairedrev"].setdefault(sel, {}).setdefault(r["config"], {})[r["group"]] = pentry(r)
        sm = SB["setmean"][sel]
        for cfg, g in sm.groupby("cfg"):
            for gn in GROUPS:
                o["dice"].setdefault(sel, {}).setdefault(cfg, {})[gn] = f"{g[gn].mean():.3f} ± {g[gn].std(ddof=1):.3f}"
                o["dicem"].setdefault(sel, {}).setdefault(cfg, {})[gn] = round(float(g[gn].mean()), 4)
        for r in SB["RL"][sel].to_dict("records"):
            o["rl"].setdefault(sel, {}).setdefault(r["config"], {})[r["group"]] = {"d": z(num(r["delta_run"], 2, plus=True)), "ci": f"[{z(num(r['lo_run'], 2))}, {z(num(r['hi_run'], 2))}]",
                "lo": z(num(r["lo_run"], 2)), "hi": z(num(r["hi_run"], 2)), "pw": pfmt(r["p_welch"]), "pwh": pfmt(r["p_welch_holm"]),
                "pperm": pfmt(r["p_perm"]), "ppermh": pfmt(r["p_perm_holm"]), "pmin": f"{r['p_perm_min']:.3f}", "nc": int(r["n_c"]), "nr": int(r["n_ref"]),
                "draw": round(float(r["delta_run"]), 3), "pwraw": float(r["p_welch"]), "ppraw": float(r["p_perm"])}
    for r in SB["ctr"].to_dict("records"): o["ctr"].setdefault(f"{r['config']}|{r['ref']}", {})[r["group"]] = pentry(r)
    o["proto"] = {}
    for c, pr in SB["proto_run"].items():
        pi = SB["proto_img"][c]
        o["proto"][c] = {"run_int": z(num(pr["est"], 2, plus=True)), "run_ci": f"[{z(num(pr['lo'], 2))}, {z(num(pr['hi'], 2))}]", "run_p": pfmt(pr["p"]),
                         "n_es": pr["n_es"], "n_fl": pr["n_fl"], "img_red": num(pi["red"], 2), "img_ci": f"{z(num(pi['lo'], 2))} to {z(num(pi['hi'], 2))}",
                         "img_pm": pfmt(pi["p_mean"]), "img_pw": pfmt(pi["p_w"]), "seeds_fl": pi["seeds_fl"], "seeds_es": pi["seeds_es"]}
    o["gates"] = {c: {"seeds": g["seeds"], "stages": {str(k): {"mean": num(v["mean"], 3, plus=True), "abs": f"{v['abs']:.3f}", "neg": f"{100 * v['neg_share']:.0f}",
                  "imgneg": f"{100 * v['img_neg']:.1f}", "att": f"{-100 * v['mean']:.1f}"} for k, v in g["stages"].items()},
                  "per_seed": {str(k): [num(x, 3, plus=True) for x in v] for k, v in g["per_seed"].items()}} for c, g in SB["gates"].items()}
    o["gains"] = {c: {"min": f"{g.values.min():.4f}", "max": f"{g.values.max():.4f}", "stage_mean": [f"{x:.4f}" for x in g.mean().values]} for c, g in SB["gains"].items()}
    o["soft"] = {sel: {c: {"wfm": f"{SB['soft'][sel].loc[c, ('wfm', 'mean')]:.3f} ± {SB['soft'][sel].loc[c, ('wfm', 'std')]:.3f}",
                           "mae": f"{SB['soft'][sel].loc[c, ('mae', 'mean')]:.3f} ± {SB['soft'][sel].loc[c, ('mae', 'std')]:.3f}"} for c in SB["soft"][sel].index} for sel in ("last", "best")}
    return o


CFGLAB = {"none": "PHDSeg (baseline)", "ffe": "+ FFE (re-implemented)", "afg_cs": "+ AFG-CS", "se": "+ SE (control)", "fca": "+ FCA (FcaNet)",
          "afg_cs_full": "+ AFG-CS-full", "ffe_glr100": "+ FFE (gain lr ×100)"}
CTRLAB = {"afg_cs|afg_cs_full": "AFG-CS − AFG-CS-full", "afg_cs|se": "AFG-CS − SE", "afg_cs|fca": "AFG-CS − FCA", "ffe_glr100|ffe": "FFE (gain lr ×100) − FFE"}
GTXT = {"Seen": "the seen sets", "Unseen": "the unseen sets", "BKAI-IGH": "BKAI-IGH", "PolypGen": "PolypGen"}
def and_list(xs): return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
def sdfmt(g, col):
    m, s = g[col].mean(), g[col].std(ddof=1)
    return f"{m:.3f} ± {'< 0.001' if s < 0.0005 else f'{s:.3f}'}"
def finalize(roots_fl, roots_es_new, source, partial, roots_es_main=()):
    runsFL, perFL = load_runs(roots_fl, RXFL)
    runsES, perES = load_runs(list(roots_es_main) + list(roots_es_new), RXES, es=True)
    SB = stage_b(runsFL, perFL, runsES, perES)
    o = format_s8b(SB, runsFL, source); o["partial"] = bool(partial)
    # run-level direct contrasts (last-epoch weights, pooled image means)
    RG = SB["RG"]["last"]; o["rlctr"] = {}
    rlc_rows = []
    for c, ref in [("afg_cs", "afg_cs_full"), ("afg_cs", "se"), ("afg_cs", "fca"), ("ffe_glr100", "ffe")]:
        if c in set(RG.cfg) and ref in set(RG.cfg):
            rl = runlevel(RG, [c], ref=ref)
            for r in rl.to_dict("records"):
                o["rlctr"].setdefault(f"{c}|{ref}", {})[r["group"]] = {"d": z(num(r["delta_run"], 2, plus=True)), "ci": f"[{z(num(r['lo_run'], 2))}, {z(num(r['hi_run'], 2))}]",
                    "pw": pfmt(r["p_welch"]), "pperm": pfmt(r["p_perm"]), "nc": int(r["n_c"]), "nr": int(r["n_ref"]), "draw": round(float(r["delta_run"]), 3)}
                rlc_rows.append([CTRLAB[f"{c}|{ref}"], r["group"], f"{int(r['n_c'])} / {int(r['n_ref'])}", z(num(r["delta_run"], 2, plus=True)),
                                 f"[{z(num(r['lo_run'], 2))}, {z(num(r['hi_run'], 2))}]", pfmt(r["p_welch"]), pfmt(r["p_perm"]), "–"])
    # AFG-CS-full with early stopping (revision runs), compared with the early-stopped baseline of Table 3 (exploratory, unadjusted)
    new_es = runsES[runsES.cfg == "afg_cs_full"]
    es_rows = None
    if len(new_es):
        rows = compare(perES["best"], "afg_cs_full"); es_rows = []
        for r in rows:
            e = pentry({**r, "p_w_holm": r["p_w"], "p_mean_holm": r["p_mean"]})
            es_rows.append([r["group"], e["n"], e["d"], f"[{e['lo']}, {e['hi']}]", e["med"], f"{e['imp']} / {e['wor']}", e["p"], e["pmu"]])
        ru = [r for r in rows if r["group"] == "Unseen"][0]; eu = pentry({**ru, "p_w_holm": ru["p_w"], "p_mean_holm": ru["p_mean"]})
        others = and_list([f"{'+' if r['delta'] > 0 and not z(num(r['delta'], 2)).startswith(MINUS) else ''}{z(num(r['delta'], 2))} pp on {GTXT[r['group']]}" for r in rows if r["group"] != "Unseen"])
        o["es_full"] = {"n": int(len(new_es)), "epochs": [int(x) for x in new_es.sort_values("seed").best_epoch],
                        "unseen": eu, "rows": {r["group"]: pentry({**r, "p_w_holm": r["p_w"], "p_mean_holm": r["p_mean"]}) for r in rows},
                        "txt": (f"stopped at epochs {'/'.join(str(x) for x in new_es.sort_values('seed').best_epoch)} and differed from the early-stopped baseline by "
                                f"{('+' if ru['delta'] > 0 else '')}{z(num(ru['delta'], 2))} pp on the unseen sets (95% CI {eu['lo']} to {eu['hi']} pp; unadjusted signed-rank p = {eu['p'] if eu['p'] != '< 0.001' else '< 0.001'}, mean test p = {eu['pmu']}) and by {others}")}
        o["h_all"] = f"{runsFL.h.sum() + new_es.h.sum():.1f}"
    # AFG-CS against AFG-CS-full, both early-stopped, over the seeds they share (added after the internal review; exploratory, unadjusted)
    esc_rows = None
    if len(new_es) and "afg_cs" in set(runsES.cfg):
        o["es_ctr"] = {"rows": {}, "rl": {}}; esc_rows = []
        for r in compare(perES["best"], "afg_cs", ref="afg_cs_full"):
            e = pentry({**r, "p_w_holm": r["p_w"], "p_mean_holm": r["p_mean"]}); o["es_ctr"]["rows"][r["group"]] = e
            esc_rows.append([r["group"], e["n"], e["d"], f"[{e['lo']}, {e['hi']}]", e["med"], f"{e['imp']} / {e['wor']}", e["p"], e["pmu"]])
        for r in runlevel(run_groups(perES["best"]), ["afg_cs"], ref="afg_cs_full").to_dict("records"):
            o["es_ctr"]["rl"][r["group"]] = {"d": z(num(r["delta_run"], 2, plus=True)), "ci": f"[{z(num(r['lo_run'], 2))}, {z(num(r['hi_run'], 2))}]",
                "pw": pfmt(r["p_welch"]), "pperm": pfmt(r["p_perm"]), "pmin": pfmt(r["p_perm_min"]), "nc": int(r["n_c"]), "nr": int(r["n_ref"]), "draw": round(float(r["delta_run"]), 3)}
    rows = supp_rows(SB, runsFL, new_es if len(new_es) else None)
    rows["s8b_rl"] += rlc_rows
    if es_rows: rows["s8b_es"] = es_rows
    if esc_rows: rows["s8b_es_ctr"] = esc_rows
    return SB, o, rows, runsFL, perFL, runsES, perES

def supp_rows(SB, runsFL, runsES_new=None):
    R = {}
    R["s8b_runs"] = [[CFGLAB[r.cfg], str(r.seed), "fixed length", str(r.best_epoch), str(r.epochs), f"{r.h:.2f}"] for r in runsFL.itertuples()]
    if runsES_new is not None and len(runsES_new):
        R["s8b_runs"] += [[CFGLAB[r.cfg], str(r.seed), "early stopping", str(r.best_epoch), str(r.epochs), f"{r.h:.2f}"] for r in runsES_new.itertuples()]
    R["s8b_dice"] = []
    for sel in ("last", "best"):
        for cfg, g in SB["setmean"][sel].groupby("cfg"):
            R["s8b_dice"].append([sel, CFGLAB[cfg], str(len(g))] + [sdfmt(g, gn) for gn in GROUPS])
    def prow(sel, r):
        e = pentry(r); return [sel, CFGLAB[r["config"]], r["group"], e["n"], e["d"], f"[{e['lo']}, {e['hi']}]", e["med"], f"{e['imp']} / {e['wor']}", e["ph"], e["pm"]]
    R["s8b_pair"] = [prow(sel, r) for sel in ("last", "best") for r in SB["fam"][sel].to_dict("records")]
    R["s8b_rev"] = [prow(sel, r) for sel in ("last", "best") for r in (SB["famrev"][sel].to_dict("records") if SB["famrev"] else [])]
    R["s8b_rev_k"] = int(len(SB["famrev"]["last"])) if SB["famrev"] else 0
    R["s8b_ctr"] = []
    for r in SB["ctr"].to_dict("records"):
        e = pentry(r); R["s8b_ctr"].append([CTRLAB[f"{r['config']}|{r['ref']}"], r["group"], e["n"], e["d"], f"[{e['lo']}, {e['hi']}]", e["med"], f"{e['imp']} / {e['wor']}", e["ph"], e["pm"]])
    R["s8b_rl"] = [[CFGLAB[r["config"]], r["group"], f"{int(r['n_c'])} / {int(r['n_ref'])}", z(num(r["delta_run"], 2, plus=True)),
                    f"[{z(num(r['lo_run'], 2))}, {z(num(r['hi_run'], 2))}]", pfmt(r["p_welch"]), pfmt(r["p_perm"]), pfmt(r["p_welch_holm"])] for r in SB["RL"]["last"].to_dict("records")]
    R["s8b_gates"] = [[CFGLAB[c], str(k), num(v["mean"], 3, plus=True), f"{v['abs']:.3f}", f"{100 * v['neg_share']:.0f}", f"{100 * v['img_neg']:.1f}", ""]
                      for c, g in SB["gates"].items() for k, v in g["stages"].items()]
    return R


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fl", nargs="+", required=True, help="result folders that hold the fixed-length runs (*_fix80)")
    ap.add_argument("--es", nargs="+", required=True, help="result folders that hold the early-stopped runs (the main runs and the revision runs)")
    ap.add_argument("--difficulty", required=True, help="difficulty.csv written by analysis.difficulty")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_blank(a.difficulty)
    os.makedirs(a.out, exist_ok=True)
    SB, s8b, rows, *_ = finalize(a.fl, [], "analysis.paper1_revision", False, roots_es_main=a.es)
    json.dump(s8b, open(os.path.join(a.out, "s8b.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(rows, open(os.path.join(a.out, "s11_rows.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {a.out}/s8b.json and {a.out}/s11_rows.json from {len(SB['RG']['last'])} fixed-length runs")


if __name__ == "__main__":
    main()
