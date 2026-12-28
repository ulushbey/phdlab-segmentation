"""Paper 2 extension (also used by the manuscript build as analysis_p2_ext.py): the factorial with six decoders (U-Net, FPN, All-MLP, PHD, EMCAD, G-CASCADE).

Reads finished runs (per_image.csv + summary.json) from the original 150 runs and the 72 extension runs and
returns the numbers the manuscript reports for the extended factorial, the deep-supervision sensitivity runs
and the comparison with the published EMCAD results. Run-level conventions follow the original analysis:
one value per run = mean over the test images of that dataset; Dice, NSD in percentage points (x100);
best epoch counted from 1.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import studentized_range
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

DSN = {"isic2018": "ISIC 2018", "busi": "BUSI", "glas": "GlaS"}
ENN = {"resnet50": "ResNet-50", "mit_b2": "MiT-B2", "tu-pvt_v2_b2": "PVTv2-B2"}
DEN = {"unet": "U-Net", "fpn": "FPN", "segformer": "All-MLP", "phd": "PHD", "emcad": "EMCAD", "gcascade": "G-CASCADE"}
DSS, ENCS = list(DSN.values()), list(ENN.values())
DECS4 = ["U-Net", "FPN", "All-MLP", "PHD"]
DECS6 = DECS4 + ["EMCAD", "G-CASCADE"]
MINUS = "\u2212"


def is_ablation(c):
    return bool(c.get("no_dec_proj") or c.get("no_skip_proj") or c.get("no_bridge") or c.get("fusion_convs", 2) != 2
                or c.get("ladder", "pow2") != "pow2" or c.get("head", "h4") != "h4")


def load(dirs):
    """Run table and per-image table for every finished Paper 2 run under the given folders."""
    runs, pers = [], []
    seen = set()
    for root in dirs:
        for s_path in sorted(Path(root).rglob("summary.json")):
            d = s_path.parent
            if d.name in seen or not (d / "per_image.csv").exists() or not d.name.startswith("p2_"):
                continue
            seen.add(d.name)
            s = json.loads(s_path.read_text())
            c = json.loads((d / "config.json").read_text())
            per = pd.read_csv(d / "per_image.csv")
            per["image_id"] = per["image_id"].astype(str)
            dsup = bool(c.get("deep_supervision", False))
            per["dsup"] = dsup
            pers.append(per)
            runs.append({"run": d.name, "ds": c["dataset"], "enc": c["encoder"], "dec": c["decoder"], "seed": int(c["seed"]),
                         "dsup": dsup, "abl": is_ablation(c), "best_epoch": int(s["best_epoch"]) + 1,
                         "epochs_run": int(s["epochs_run"]), "train_h": s["train_seconds"] / 3600, "n_test": len(per),
                         "dice": per.dice.mean(), "nsd": per.nsd.mean(), "hd95": per.hd95.mean(), "hd95_median": per.hd95.median(),
                         "best_val": float(s.get("best_val_dice", float("nan"))), "train_s": float(s["train_seconds"]),
                         "params_M": c["params_total"] / 1e6, "dparams_M": c["params_decoder"] / 1e6})
    rr = pd.DataFrame(runs)
    rr["Dset"], rr["Enc"], rr["Dec"] = rr.ds.map(DSN), rr.enc.map(ENN), rr.dec.map(DEN)
    return rr, pd.concat(pers, ignore_index=True)


def n_(x, d=2, plus=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:+.{d}f}" if plus else f"{x:.{d}f}"
    if float(s.replace("+", "")) == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", MINUS)


def p_(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    if p < 0.001:
        return "< 0.001"
    if p >= 0.995:
        return "1.00"
    if round(p, 3) < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}"


def ms_str(vals, d=3):
    vals = np.asarray(vals, float)
    return f"{vals.mean():.{d}f} ± {vals.std(ddof=1):.{d}f}".replace("-", MINUS)


def anova2(g, y):
    m = smf.ols(f"{y} ~ C(Enc) * C(Dec)", data=g).fit()
    a = sm.stats.anova_lm(m, typ=2)
    mse = a.loc["Residual", "sum_sq"] / a.loc["Residual", "df"]
    a["eta2"] = a.sum_sq / a.sum_sq.sum()
    a["omega2_p"] = (a.sum_sq - a.df * mse) / (a.sum_sq + (len(g) - a.df) * mse)
    a["ms"] = a.sum_sq / a.df
    return a, mse


def factorial_numbers(fac, decs):
    """Everything the manuscript reports for one factorial (decoder set `decs`)."""
    k = len(decs)
    fac = fac[fac.Dec.isin(decs)].copy()
    fac["y"] = 100 * fac.dice
    fac["y_nsd"] = 100 * fac.nsd
    out = {"k": k, "n_runs": int(len(fac)), "by_ds": {}}
    for ds in DSS:
        g = fac[fac.Dset == ds]
        a, mse = anova2(g, "y")
        df_e = int(a.loc["Residual", "df"])
        cm = g.groupby(["Enc", "Dec"]).y.mean().unstack()[decs].loc[ENCS]
        csd = g.groupby(["Enc", "Dec"]).y.std(ddof=1).unstack()[decs].loc[ENCS]
        msd, msi = a.loc["C(Dec)", "ms"], a.loc["C(Enc):C(Dec)", "ms"]
        n_enc, n_seed = len(ENCS), int(g.groupby(["Enc", "Dec"]).size().min())
        ratio = math.sqrt(max(0, (msd - mse) / (n_enc * n_seed)) + max(0, (msi - mse) / n_seed)) / math.sqrt(mse)
        dm = cm.mean(0)
        se_pair = math.sqrt(2 * mse / (n_enc * n_seed))
        q = studentized_range.ppf(0.95, k, df_e) / math.sqrt(2)
        pairs = list(itertools.combinations(decs, 2))
        maxdiff = max(abs(dm[i] - dm[j]) for i, j in pairs)
        bound = max(abs(dm[i] - dm[j]) + q * se_pair for i, j in pairs)
        mde = TTestIndPower().solve_power(nobs1=n_enc * n_seed, alpha=0.05, power=0.8, ratio=1.0) * math.sqrt(mse)
        spread_dec = (cm.max(1) - cm.min(1))
        spread_enc = (cm.max(0) - cm.min(0))
        a_n, mse_n = anova2(g, "y_nsd")
        out["by_ds"][ds] = {
            "df_e": df_e, "mse": mse, "seed_sd": math.sqrt(mse),
            "terms": {t: {"df": int(a.loc[key, "df"]), "F": None if t == "Residual" else float(a.loc[key, "F"]),
                          "p": None if t == "Residual" else float(a.loc[key, "PR(>F)"]), "eta": float(a.loc[key, "eta2"]),
                          "om": None if t == "Residual" else float(a.loc[key, "omega2_p"])}
                      for t, key in (("encoder", "C(Enc)"), ("decoder", "C(Dec)"), ("encoder × decoder", "C(Enc):C(Dec)"), ("Residual", "Residual"))},
            "nsd_terms": {t: {"eta": float(a_n.loc[key, "eta2"]), "p": None if t == "Residual" else float(a_n.loc[key, "PR(>F)"])}
                          for t, key in (("encoder", "C(Enc)"), ("decoder", "C(Dec)"), ("encoder × decoder", "C(Enc):C(Dec)"), ("Residual", "Residual"))},
            "vc_ratio": ratio, "dm": dm.to_dict(), "maxdiff": maxdiff, "tukey_bound": bound, "mde": mde,
            "spread_dec": [float(spread_dec.min()), float(spread_dec.max())],
            "spread_enc": [float(spread_enc.min()), float(spread_enc.max())],
            "cell_mean": cm.to_dict(), "cell_sd": csd.to_dict(),
            "best": {"enc": cm.stack().idxmax()[0], "dec": cm.stack().idxmax()[1], "v": float(cm.stack().max())},
        }
    # ranks: nine dataset-encoder blocks and three dataset blocks
    bm = fac.groupby(["Dset", "Enc", "Dec"]).y.mean().unstack()[decs]
    rk9 = bm.rank(axis=1, ascending=False)
    fr9 = stats.friedmanchisquare(*[bm[c].values for c in decs])
    qk = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}[k]
    dmat = fac.groupby(["Dset", "Dec"]).y.mean().unstack()[decs].loc[DSS]
    rk3 = dmat.rank(axis=1, ascending=False)
    fr3 = stats.friedmanchisquare(*[dmat[c].values for c in decs])
    out["ranks9"] = {"mean": rk9.mean().to_dict(), "chi2": float(fr9.statistic), "p": float(fr9.pvalue),
                     "cd": qk * math.sqrt(k * (k + 1) / (6 * len(bm)))}
    out["ranks3"] = {"mean": rk3.mean().to_dict(), "chi2": float(fr3.statistic), "p": float(fr3.pvalue),
                     "cd": qk * math.sqrt(k * (k + 1) / (6 * len(dmat))), "rk": rk3.to_dict()}
    # all decoder pairs within each dataset-encoder block, run level, t test with the dataset's MS_E
    rows = []
    for ds in DSS:
        g = fac[fac.Dset == ds]
        mse, df_e = out["by_ds"][ds]["mse"], out["by_ds"][ds]["df_e"]
        for enc in ENCS:
            cmean = g[g.Enc == enc].groupby("Dec").y.mean()
            for a_, b_ in itertools.combinations(decs, 2):
                d = cmean[a_] - cmean[b_]
                rows.append((ds, enc, a_, b_, d, 2 * stats.t.sf(abs(d / math.sqrt(2 * mse / 3)), df_e)))
    pr = pd.DataFrame(rows, columns=["ds", "enc", "a", "b", "d", "p"])
    pr["ph"] = multipletests(pr.p, method="holm")[1]
    i = pr.p.idxmin()
    out["pairs"] = {"n": int(len(pr)), "min_p": float(pr.p.min()), "min_ph": float(pr.ph.min()),
                    "min_row": pr.loc[i, ["ds", "enc", "a", "b"]].tolist(), "min_d": float(pr.loc[i, "d"]),
                    "n_raw05": int((pr.p < 0.05).sum()), "n_holm05": int((pr.ph < 0.05).sum())}
    # channel-mismatch contrasts: gain over U-Net with the two transformers minus the gain with ResNet-50
    did = []
    for ds in DSS:
        cm = pd.DataFrame(out["by_ds"][ds]["cell_mean"])  # index: encoder, columns: decoder
        mse, df_e = out["by_ds"][ds]["mse"], out["by_ds"][ds]["df_e"]
        tq = stats.t.ppf(0.975, df_e)
        n_seed_c = int(fac[fac.Dset == ds].groupby(["Enc", "Dec"]).size().min())
        for dec in [d for d in decs if d != "U-Net"]:
            gT = ((cm.loc["MiT-B2", dec] - cm.loc["MiT-B2", "U-Net"]) + (cm.loc["PVTv2-B2", dec] - cm.loc["PVTv2-B2", "U-Net"])) / 2
            gC = cm.loc["ResNet-50", dec] - cm.loc["ResNet-50", "U-Net"]
            est, se = gT - gC, math.sqrt(mse)
            pl = (cm.loc["MiT-B2", dec] - cm.loc["MiT-B2", "U-Net"]) - (cm.loc["PVTv2-B2", dec] - cm.loc["PVTv2-B2", "U-Net"])
            se_pl = math.sqrt(4 * mse / n_seed_c)
            did.append({"ds": ds, "dec": dec, "gT": gT, "gC": gC, "did": est, "lo": est - tq * se, "hi": est + tq * se,
                        "p2": 2 * stats.t.sf(abs(est / se), df_e), "p1": stats.t.sf(est / se, df_e),
                        "pl": pl, "pl_lo": pl - tq * se_pl, "pl_hi": pl + tq * se_pl, "pl_p": 2 * stats.t.sf(abs(pl / se_pl), df_e)})
    dd = pd.DataFrame(did)
    dd["p2h"] = multipletests(dd.p2, method="holm")[1]
    dd["p1h"] = multipletests(dd.p1, method="holm")[1]
    out["did"] = dd.to_dict(orient="records")
    # pooled three-way ANOVA, Dice standardised by each dataset's seed SD
    fac["z"] = [(y - fac[fac.Dset == d_].y.mean()) / out["by_ds"][d_]["seed_sd"] for y, d_ in zip(fac.y, fac.Dset)]
    az = sm.stats.anova_lm(smf.ols("z ~ C(Dset) * C(Enc) * C(Dec)", fac).fit(), typ=2)
    az["eta"] = az.sum_sq / az.sum_sq.sum()
    out["pooled"] = {t: {"df": int(az.loc[key, "df"]), "F": None if t == "Residual" else float(az.loc[key, "F"]),
                         "p": None if t == "Residual" else float(az.loc[key, "PR(>F)"]), "eta": float(az.loc[key, "eta"])}
                     for t, key in (("dataset", "C(Dset)"), ("encoder", "C(Enc)"), ("decoder", "C(Dec)"), ("dataset × encoder", "C(Dset):C(Enc)"),
                                    ("dataset × decoder", "C(Dset):C(Dec)"), ("encoder × decoder", "C(Enc):C(Dec)"),
                                    ("dataset × encoder × decoder", "C(Dset):C(Enc):C(Dec)"), ("Residual", "Residual"))}
    return out


def grid(fac, metric, digits):
    g = {}
    for ds in DSS:
        for enc in ENCS:
            sub = fac[(fac.Dset == ds) & (fac.Enc == enc)]
            g[f"{ds}|{enc}"] = {c: ms_str(sub[sub.Dec == c].sort_values("seed")[metric].values, digits)
                                for c in DECS6 if (sub.Dec == c).any()}
    return g


def deep_supervision(rr, per):
    """EMCAD and G-CASCADE on PVTv2-B2, trained with and without the multi-output loss of their official scripts."""
    res = {}
    for dec in ("EMCAD", "G-CASCADE"):
        for ds in DSS:
            a = rr[(rr.Dec == dec) & (rr.Enc == "PVTv2-B2") & (rr.Dset == ds) & ~rr.abl]
            off, on = a[~a.dsup].set_index("seed").dice * 100, a[a.dsup].set_index("seed").dice * 100
            seeds = sorted(set(off.index) & set(on.index))
            if not seeds:
                continue
            dif = on.loc[seeds] - off.loc[seeds]
            # image level: seed-averaged Dice per test image, paired Wilcoxon and bootstrap CI of the mean difference
            p = per[(per.decoder == ("emcad" if dec == "EMCAD" else "gcascade")) & (per.encoder == "tu-pvt_v2_b2")
                    & (per.dataset == {v: k for k, v in DSN.items()}[ds]) & per.seed.isin(seeds)]
            w = p.groupby(["subset", "image_id", "dsup"]).dice.mean().unstack("dsup").dropna()
            dimg = 100 * (w[True] - w[False]).values
            rng = np.random.default_rng(20261228)
            boot = [rng.choice(dimg, len(dimg), replace=True).mean() for _ in range(5000)]
            wil = stats.wilcoxon(dimg) if np.any(dimg != 0) else None
            res[f"{dec}|{ds}"] = {"n_seeds": len(seeds), "off": ms_str(off.loc[seeds].values, 2), "on": ms_str(on.loc[seeds].values, 2),
                                  "d_run": float(dif.mean()), "d_run_sd": float(dif.std(ddof=1)) if len(seeds) > 1 else None,
                                  "n_img": int(len(dimg)), "d_img": float(dimg.mean()),
                                  "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
                                  "p_wil": float(wil.pvalue) if wil is not None else 1.0}
    if res:
        pv = [v["p_wil"] for v in res.values()]
        ph = multipletests(pv, method="holm")[1]
        for (k_, v), h in zip(res.items(), ph):
            v["p_wil_holm"] = float(h)
    return res


def run_all(dirs):
    rr, per = load(dirs)
    fac = rr[~rr.abl & ~rr.dsup].copy()
    out = {"n_runs_total": int(len(rr)), "n_ext": int(rr.Dec.isin(["EMCAD", "G-CASCADE"]).sum()),
           "n_ds": int(rr.dsup.sum()), "ext_h": float(rr[rr.Dec.isin(["EMCAD", "G-CASCADE"])].train_h.sum()),
           "f4": factorial_numbers(fac, DECS4),
           "f6": factorial_numbers(fac, DECS6) if set(DECS6) <= set(fac.Dec) else None,
           "grid_dice": grid(fac, "dice", 3), "grid_hd95": grid(fac, "hd95", 2), "grid_nsd": grid(fac, "nsd", 3),
           "ds": deep_supervision(rr, per)}
    ext = rr[rr.Dec.isin(["EMCAD", "G-CASCADE"]) & ~rr.dsup]
    out["ext_epochs"] = {ds: {"med": float(g.best_epoch.median()), "min": int(g.best_epoch.min()), "max": int(g.best_epoch.max()),
                              "ran_max": int(g.epochs_run.max())} for ds, g in ext.groupby("Dset")}
    return out, rr, per


EPOCH_LIMIT = {"ISIC 2018": 40, "BUSI": 100, "GlaS": 200}


def f2s(x, d=2, plus=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    t = f"{x:+.{d}f}" if plus else f"{x:.{d}f}"
    return t.replace("-", MINUS)


def pct_ms(f, ds, enc, dec):
    m, sd = f["by_ds"][ds]["cell_mean"][dec][enc], f["by_ds"][ds]["cell_sd"][dec][enc]
    return f"{m:.2f} ± {sd:.2f}".replace("-", MINUS)


def export(dirs, eff_csv=None):
    """The numbers and table rows that the CMPB manuscript (p2c.js) and its supplement (p2c_supp.js) read."""
    out, rr, per = run_all(dirs)
    X = {k: out[k] for k in ("n_runs_total", "n_ext", "n_ds", "ext_h", "f4", "f6", "grid_dice", "grid_hd95", "grid_nsd", "ds", "ext_epochs")}
    # cost of the two recent decoders (efficiency_p2_ext.csv)
    X["t2"] = {}
    if eff_csv and Path(eff_csv).exists():
        e = pd.read_csv(eff_csv)
        for r in e.itertuples():
            k = f"{ENN[r.encoder]}|{DEN[r.decoder]}"
            X["t2"][k] = {"dparams": f"{r.decoder_params_M:.3f}", "params": f"{r.params_M:.3f}", "gmacs": f"{r.GMACs:.3f}",
                          "fps32": f"{r.fps_fp32:.1f}", "fps16": f"{r.fps_fp16:.1f}"}
    ext = rr[rr.Dec.isin(["EMCAD", "G-CASCADE"])].copy()
    # Table S1 rows for the extension runs
    rows = []
    for (ds, enc), g in ext.sort_values(["Dset", "Enc", "Dec", "dsup", "seed"]).groupby(["Dset", "Enc"], sort=False):
        for r in g.itertuples():
            rows.append([ds, enc, r.Dec + (" (DS)" if r.dsup else ""), int(r.seed), int(r.best_epoch), int(r.epochs_run), EPOCH_LIMIT[ds],
                         f"{r.train_s / 60:.1f}", f"{100 * r.dice:.2f}", f"{r.nsd:.3f}", f"{r.hd95:.1f}", f"{r.hd95_median:.1f}",
                         f2s(r.best_val, 4)])
    order = {d: i for i, d in enumerate(DSS)}
    X["s1_ext"] = sorted(rows, key=lambda r: (order[r[0]], ENCS.index(r[1])))
    f6 = out["f6"]
    if f6 is not None:
        # post hoc (added after the extension results were seen): the decoder test without one of the two recent decoders
        fac6 = rr[~rr.abl & ~rr.dsup].copy()
        fac6["y"] = 100 * fac6.dice
        X["f6_drop"] = {}
        for ds in DSS:
            X["f6_drop"][ds] = {}
            for drop in ("EMCAD", "G-CASCADE"):
                g = fac6[(fac6.Dset == ds) & fac6.Dec.isin(DECS6) & (fac6.Dec != drop)]
                a_, _ = anova2(g, "y")
                r_ = a_.loc["C(Dec)"]
                X["f6_drop"][ds][drop] = {"F": float(r_.F), "df1": int(r_.df), "df2": int(a_.loc["Residual"].df), "p": float(r_["PR(>F)"])}
        # Table 9: the two recent decoders against the four original ones
        X["t9"] = {}
        for ds in DSS:
            for enc in ENCS:
                cm = f6["by_ds"][ds]["cell_mean"]  # {decoder: {encoder: mean}}
                four = {d: cm[d][enc] for d in DECS4}
                best = max(four, key=four.get)
                X["t9"][f"{ds}|{enc}"] = {
                    "emcad": pct_ms(f6, ds, enc, "EMCAD"), "gcascade": pct_ms(f6, ds, enc, "G-CASCADE"),
                    "range": f"{min(four.values()):.2f}–{max(four.values()):.2f}", "best": f"{four[best]:.2f} ({best})",
                    "emcad_m": cm["EMCAD"][enc], "gcascade_m": cm["G-CASCADE"][enc], "four_min": min(four.values()), "four_max": max(four.values()),
                    "best_dec": best, "best_m": four[best]}
        # Table S7: DiD of the two recent decoders, Holm over their six contrasts
        d6 = pd.DataFrame(f6["did"])
        d6 = d6[d6.dec.isin(["EMCAD", "G-CASCADE"])].copy()
        d6["p2h6"] = multipletests(d6.p2, method="holm")[1]
        X["did_ext"] = d6.to_dict(orient="records")
        X["s7"] = [[r.ds if i % 2 == 0 else "", r.dec, f2s(r.gT, 2, True), f2s(r.gC, 2, True), f2s(r.did, 2, True),
                    f"[{f2s(r.lo)}, {f2s(r.hi)}]", p_(r.p2h6), f"{f2s(r.pl, 2, True)} [{f2s(r.pl_lo)}, {f2s(r.pl_hi)}]"]
                   for i, r in enumerate(d6.sort_values(["ds", "dec"], key=lambda c: c.map(order) if c.name == "ds" else c).itertuples())]
    return X, rr, per


def write_tables(X, rr, out):
    """CSV tables of the extension for the repository (results/paper2_ext/) and the numbers file the manuscript reads."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ext = rr[rr.Dec.isin(["EMCAD", "G-CASCADE"])].copy()
    ext["deep_supervision"] = ext.dsup
    ext["train_min"] = ext.train_s / 60
    cols = ["run", "Dset", "Enc", "Dec", "deep_supervision", "seed", "best_epoch", "epochs_run", "train_min", "n_test",
            "dice", "nsd", "hd95", "hd95_median", "best_val", "params_M", "dparams_M"]
    ext[cols].rename(columns={"Dset": "dataset", "Enc": "encoder", "Dec": "decoder", "best_epoch": "selected_epoch"}) \
        .sort_values(["dataset", "encoder", "decoder", "deep_supervision", "seed"]).to_csv(out / "ext_runs.csv", index=False)
    if X.get("t2"):
        pd.DataFrame([{"encoder": k.split("|")[0], "decoder": k.split("|")[1], **v} for k, v in X["t2"].items()]) \
            .to_csv(out / "table2_recent_decoders_cost.csv", index=False)
    if X.get("f6"):
        pd.DataFrame([{"dataset": k.split("|")[0], "encoder": k.split("|")[1], "EMCAD": r["emcad"], "G-CASCADE": r["gcascade"],
                       "four_original_range": r["range"], "best_original": r["best"]} for k, r in X["t9"].items()]) \
            .to_csv(out / "table9_recent_decoders_dice.csv", index=False)
        rows = []
        for ds, b in X["f6"]["by_ds"].items():
            for t, e in b["terms"].items():
                rows.append({"dataset": ds, "term": "seed (residual)" if t == "Residual" else t, "df": e["df"], "F": e.get("F"), "p": e.get("p"),
                             "eta2": e["eta"], "partial_omega2": e.get("om"), "decoder_sd_over_seed_sd": b["vc_ratio"],
                             "largest_decoder_difference_pp": b["maxdiff"], "tukey_bound_pp": b["tukey_bound"]})
        pd.DataFrame(rows).to_csv(out / "table10_anova_six_decoders.csv", index=False)
        pd.DataFrame(X["did_ext"]).rename(columns={"ds": "dataset", "dec": "decoder", "gT": "gain_transformers", "gC": "gain_resnet50",
                                                   "p2": "p_two_sided", "p2h6": "p_two_sided_holm6", "pl": "same_width_control",
                                                   "pl_lo": "control_lo", "pl_hi": "control_hi", "pl_p": "control_p"}) \
            .to_csv(out / "tableS6_did_recent_decoders.csv", index=False)
    pd.DataFrame([{"decoder": k.split("|")[0], "dataset": k.split("|")[1], **v} for k, v in X["ds"].items()]) \
        .to_csv(out / "table11_deep_supervision.csv", index=False)
    (out / "p2_ext_numbers.json").write_text(json.dumps(X, indent=1, default=float, ensure_ascii=False))
    return sorted(p.name for p in out.iterdir())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Paper 2 extension: six-decoder factorial, deep supervision and the tables of the article")
    ap.add_argument("--results", nargs="+", required=True, help="folders that hold the run folders (original and extension runs)")
    ap.add_argument("--efficiency", default=None, help="efficiency_p2_ext.csv written by the extension notebook")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X_, rr_, _ = export(a.results, a.efficiency)
    print("\n".join(write_tables(X_, rr_, a.out)))
