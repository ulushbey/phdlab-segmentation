"""All tables and figures of Paper 1 from finished runs.

    python -m analysis.paper1_stats --results results [more result folders] --data-root data \
        --efficiency results/efficiency_p1.csv --out results/analysis_p1

Table and figure numbers match the manuscript: 1 cost, 2 Dice by test set, 3 paired tests, 4 difficulty regression,
5 ablation, 6 gate correlations, 7 second encoder, 8 all metrics; Figures 2-3 (Figure 4 from analysis.qualitative). Every value printed here is what goes
into the manuscript; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from . import plotting as P
from .common import (PRANET, POLYPGEN, SEEN, UNSEEN, blank_keys, bootstrap_ci, fmt_ms, holm, load_results,
                     paired_test, split_blank, write_table)
from .difficulty import compute as compute_difficulty

NAMES = {"none": "PHDSeg (baseline)", "ffe": "+ FFE (re-implemented)", "shg": "+ SHG (static, signed)",
         "se": "+ SE (control)", "fca": "+ FCA (FcaNet)",
         "afg_c": "+ AFG-C", "afg_s": "+ AFG-S", "afg_cs": "+ AFG-CS", "afg_cs_u": "+ AFG-CS unsigned"}
MAIN = ["none", "ffe", "shg", "se", "fca", "afg_cs"]
ABL = ["ffe", "shg", "afg_cs_u", "afg_cs", "afg_c", "afg_s"]
# 2 x 2 design: gain (static / input-conditioned) x sign (amplify only / signed)
DESIGN = {"none": ("–", "–"), "ffe": ("static", "+ only"), "shg": ("static", "±"), "afg_cs_u": ("input (C+S)", "+ only"),
          "afg_cs": ("input (C+S)", "±"), "afg_c": ("input (C)", "±"), "afg_s": ("input (S)", "±")}
GROUPS = {"Seen": SEEN, "Unseen": UNSEEN}


def label(df):
    enc = df["encoder"].map(lambda e: "" if e == "mit_b2" else " [PVTv2-B2]")
    tau = df["tau"].map(lambda t: "" if abs(t - 0.25) < 1e-9 else f" (tau={t:g})")
    return df["freq"].map(NAMES) + tau + enc


def add_group_means(rm, metric):
    """Per-run means over groups of test sets (Seen, Unseen, BKAI, PolypGen avg, External)."""
    rows = []
    for run, g in rm.groupby("run"):
        base = g.iloc[0][["label", "freq", "tau", "encoder", "seed", "run"]].to_dict()
        by = g.set_index("subset")[metric]
        for name, sets in GROUPS.items():
            if all(s in by for s in sets):
                rows.append({**base, "subset": name, metric: by[sets].mean()})
        pg = [s for s in POLYPGEN if s in by]
        if pg:
            rows.append({**base, "subset": "PolypGen", metric: by[pg].mean()})
        ext = [by["BKAI-IGH"]] if "BKAI-IGH" in by else []
        if pg:
            ext.append(by[pg].mean())
        if ext:
            rows.append({**base, "subset": "External", metric: float(np.mean(ext))})
    return pd.concat([rm, pd.DataFrame(rows)], ignore_index=True)


def table_main(per, out):
    d = per[(per.encoder == "mit_b2") & (np.isclose(per.tau, 0.25))]
    rm = d.groupby(["label", "freq", "tau", "encoder", "seed", "run", "subset"])["dice"].mean().reset_index()
    rm = add_group_means(rm, "dice")
    cols = PRANET + ["BKAI-IGH", "PolypGen", "Seen", "Unseen", "External"]
    rows = []
    for f in MAIN + [x for x in ABL if x not in MAIN]:
        g = rm[rm.freq == f]
        if g.empty:
            continue
        row = {"Configuration": NAMES[f], "seeds": g.seed.nunique()}
        for c in cols:
            row[c] = fmt_ms(g[g.subset == c].sort_values("seed")["dice"].values)
        rows.append(row)
    t2 = pd.DataFrame(rows)
    write_table(t2, out, "table2_main_dice", "Table 2. Mean Dice (mean ± SD over seeds)")
    if not t2.empty:  # manuscript layout: one row per test set, one column per configuration
        tt = t2.drop(columns="seeds").set_index("Configuration").T.reset_index().rename(columns={"index": "Test set"})
        write_table(tt, out, "table2_main_dice_by_set", "Table 2 (manuscript layout). Dice, mean ± SD over seeds")
    return rm


def paired_family(per, configs, ref, encoder="mit_b2", tau=0.25, metric="dice"):
    """Image-level paired comparison of each configuration against `ref` (seed-averaged)."""
    d = per[(per.encoder == encoder)]
    d = d[np.isclose(d.tau, tau) | (d.freq == "none")]
    avg = d.groupby(["freq", "subset", "image_id"])[metric].mean().reset_index()
    wide = avg.pivot_table(index=["subset", "image_id"], columns="freq", values=metric).reset_index()
    sets = {"Seen": SEEN, "Unseen": UNSEEN, "BKAI-IGH": ["BKAI-IGH"], "PolypGen": POLYPGEN}
    rows = []
    for c in configs:
        if c not in wide or ref not in wide:
            continue
        for gname, members in sets.items():
            w = wide[wide.subset.isin(members)].dropna(subset=[c, ref])
            if w.empty:
                continue
            t = paired_test(w[ref].values, w[c].values)
            dd = w[c].values - w[ref].values
            lo, hi = bootstrap_ci(dd)
            rows.append({"Configuration": NAMES[c], "Test group": gname, "n images": t["n"],
                         "ΔDice (pp)": 100 * t["mean_diff"], "95% CI (pp)": f"[{100 * lo:.2f}, {100 * hi:.2f}]",
                         "median Δ (pp)": 100 * t.get("median_diff", np.nan),
                         "improved (%)": 100 * np.mean(dd > 1e-9), "worsened (%)": 100 * np.mean(dd < -1e-9),
                         "r_rb": t["r_rb"], "p": t["p"]})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p (Holm)"] = holm(res["p"].fillna(1.0).values)
    return res


def table_full_metrics(per, out):
    d = per[(per.encoder == "mit_b2") & np.isclose(per.tau, 0.25) & per.freq.isin(["none", "ffe", "afg_cs"]) & per.subset.isin(PRANET)]
    rows = []
    for (f, s), g in d.groupby(["freq", "subset"]):
        rm = g.groupby("seed")[["dice", "iou", "sm", "em", "wfm", "mae"]].mean()
        rows.append({"Configuration": NAMES[f], "Test set": s, **{m: fmt_ms(rm[m].values) for m in rm.columns}})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["_o"] = res["Test set"].map(PRANET.index)
        res = res.sort_values(["_o", "Configuration"]).drop(columns="_o")
    write_table(res, out, "table8_full_metrics", "Table 8. Dice, IoU, S-measure, mean E-measure, weighted F-measure, MAE")


def table_ablation(per, out):
    d = per[per.encoder == "mit_b2"]
    keep = d.freq.isin(ABL) | (d.freq == "none")
    rm = d[keep].groupby(["label", "freq", "tau", "encoder", "seed", "run", "subset"])["dice"].mean().reset_index()
    rm = add_group_means(rm, "dice")
    rows = []
    order = ["none"] + ABL
    for (lab, f, t), g in rm.groupby(["label", "freq", "tau"]):
        gain, sign = DESIGN.get(f, ("?", "?"))
        rows.append({"_o": (order.index(f) if f in order else 99, t), "Variant": lab, "Gain": gain, "Sign": sign,
                     "τ": "–" if f == "none" else f"{t:g}",
                     "Seen": fmt_ms(g[g.subset == "Seen"].dice), "Unseen": fmt_ms(g[g.subset == "Unseen"].dice),
                     "External": fmt_ms(g[g.subset == "External"].dice), "seeds": g.seed.nunique()})
    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values("_o").drop(columns="_o")
    write_table(res, out, "table5_ablation", "Table 5. Static vs input-conditioned gain, sign, gate form and cut-off (Dice)")


def difficulty_analysis(per, diff, out):
    d = per[(per.encoder == "mit_b2") & np.isclose(per.tau, 0.25)]
    avg = d.groupby(["freq", "subset", "image_id"])["dice"].mean().reset_index()
    wide = avg.pivot_table(index=["subset", "image_id"], columns="freq", values="dice").reset_index()
    wide = wide.merge(diff, on=["subset", "image_id"], how="inner")
    desc = ["contrast", "hf_ratio", "log_area", "specular"]
    titles = {"contrast": "Boundary contrast (ΔE)", "hf_ratio": "High-frequency energy",
              "log_area": "Polyp size (log area)", "specular": "Specular highlights"}
    cmp = [c for c in ("afg_cs", "ffe", "se") if c in wide]
    # quartile-stratified Δ (pooled over all test images)
    rows = []
    for dsc in desc:
        w = wide.dropna(subset=[dsc])
        q = pd.qcut(w[dsc].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        for c in cmp:
            for qq in ["Q1", "Q2", "Q3", "Q4"]:
                m = (q == qq).values
                diffs = (w.loc[m, c] - w.loc[m, "none"]).values
                lo, hi = bootstrap_ci(diffs)
                rows.append({"descriptor": dsc, "quartile": qq, "config": c, "n": int(m.sum()),
                             "range": f"{w.loc[m, dsc].min():.3g}–{w.loc[m, dsc].max():.3g}",
                             "delta_pp": 100 * np.nanmean(diffs), "lo_pp": 100 * lo, "hi_pp": 100 * hi})
    strat = pd.DataFrame(rows)
    write_table(strat, out, "table_s1_stratified_delta", "Supplementary: ΔDice by difficulty quartile")
    # Figure 3: small multiples, one panel per descriptor
    P.setup()
    fig, axes = P.plt.subplots(1, 4, figsize=(7.6, 2.3), sharey=True)
    for ax, dsc in zip(axes, desc):
        s = strat[strat.descriptor == dsc]
        for k, c in enumerate(cmp):
            sc = s[s.config == c]
            x = np.arange(4) + (k - (len(cmp) - 1) / 2) * 0.12
            ax.errorbar(x, sc.delta_pp, yerr=[sc.delta_pp - sc.lo_pp, sc.hi_pp - sc.delta_pp], color=P.SERIES[k],
                        marker="o", ms=4, lw=1.5, capsize=0, label=NAMES[c].replace("+ ", ""))
        ax.axhline(0, color=P.AXIS, lw=0.8, zorder=0)
        ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_title(titles[dsc], fontsize=7.5)
        ax.set_xlabel("quartile (low → high)")
    axes[0].set_ylabel("ΔDice vs baseline (pp)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    P.save(fig, out, "figure2_difficulty_stratified")
    # Table 6: regression of the per-image gain on standardised descriptors
    rows = []
    for c in cmp:
        w = wide.dropna(subset=desc + [c, "none"]).copy()
        w["delta"] = 100 * (w[c] - w["none"])
        use = [dsc for dsc in desc if w[dsc].std(ddof=0) > 0]
        for dsc in use:
            w[dsc + "_z"] = (w[dsc] - w[dsc].mean()) / w[dsc].std(ddof=0)
        if len(w) < len(use) + 10 or not use:
            continue
        rhs = " + ".join(d + "_z" for d in use) + (" + C(subset)" if w.subset.nunique() > 1 else "")
        fit = smf.ols("delta ~ " + rhs, data=w).fit(cov_type="HC3")
        for dsc in use:
            k = dsc + "_z"
            lo, hi = fit.conf_int().loc[k]
            rows.append({"Configuration": NAMES[c], "Descriptor (per SD)": titles[dsc], "β (pp)": fit.params[k],
                         "95% CI": f"[{lo:.2f}, {hi:.2f}]", "p": fit.pvalues[k], "n": int(fit.nobs)})
    write_table(pd.DataFrame(rows), out, "table4_difficulty_regression",
                "Table 4. Per-image ΔDice regressed on standardised difficulty descriptors (HC3 SE, test-set fixed effects)")
    return wide


def gate_analysis(per, diff, out):
    g = per[(per.encoder == "mit_b2") & np.isclose(per.tau, 0.25) & per.freq.isin(["afg_cs", "afg_c", "afg_s"])]
    cols = [c for c in g.columns if c.startswith("g_mean_s")]
    if not cols:
        return
    avg = g.groupby(["freq", "subset", "image_id"])[cols].mean().reset_index().merge(diff, on=["subset", "image_id"])
    rows = []
    for f, gg in avg.groupby("freq"):
        for c in cols:
            for dsc in ["contrast", "hf_ratio", "log_area", "specular"]:
                w = gg.dropna(subset=[c, dsc])
                rho, p = stats.spearmanr(w[c], w[dsc])
                rows.append({"Configuration": NAMES[f], "stage": c[-1], "descriptor": dsc, "spearman_rho": rho, "p": p,
                             "mean_gate": w[c].mean(), "n": len(w)})
    res = pd.DataFrame(rows)
    res["p (Holm)"] = holm(res["p"].fillna(1).values)
    write_table(res, out, "table6_gate_correlations", "Table 6. Spearman correlation between mean signed gate and difficulty")
    prim = res[res.Configuration == NAMES["afg_cs"]].copy()
    if not prim.empty:  # manuscript layout: stage x descriptor, "rho (Holm p)"
        prim["cell"] = prim.apply(lambda r: "–" if pd.isna(r.spearman_rho) else f"{r.spearman_rho:+.2f} ({r['p (Holm)']:.3g})", axis=1)
        mat = prim.pivot(index="stage", columns="descriptor", values="cell")
        mat["mean gate"] = prim.groupby("stage")["mean_gate"].first().map(lambda v: f"{v:+.3f}")
        write_table(mat.reset_index(), out, "table6_gate_matrix", "Table 6 (manuscript layout). AFG-CS gate vs descriptors")
    # Figure 4: rho per stage for the primary model, one panel per descriptor
    r = res[res.Configuration == NAMES["afg_cs"]]
    if r.empty:
        return
    P.setup()
    fig, axes = P.plt.subplots(1, 4, figsize=(7.2, 1.9), sharey=True)
    for ax, dsc in zip(axes, ["contrast", "hf_ratio", "log_area", "specular"]):
        s = r[r.descriptor == dsc].sort_values("stage")
        ax.bar(s.stage, s.spearman_rho, color=P.SERIES[0], width=0.6)
        ax.axhline(0, color=P.AXIS, lw=0.8)
        ax.set_title(dsc, fontsize=7.5)
        ax.set_xlabel("encoder stage")
    axes[0].set_ylabel("Spearman ρ (gate, descriptor)")
    P.save(fig, out, "figure3_gate_behaviour")


def table_runs(per, summ, out):
    """Supplementary Table S5: run-level Dice next to the epoch that early stopping selected."""
    rm = per.groupby(["label", "freq", "tau", "encoder", "seed", "run", "subset"])["dice"].mean().reset_index()
    rm = add_group_means(rm, "dice")
    keep = ["Seen", "Unseen", "BKAI-IGH", "PolypGen"]
    w = rm[rm.subset.isin(keep)].pivot_table(index=["run", "label", "seed"], columns="subset", values="dice").reset_index()
    w = w.merge(summ[["run", "best_epoch", "epochs_run", "train_h"]], on="run", how="left")
    prob = [m for m in ("wfm", "sm", "mae") if m in per]
    if prob:  # probability-map metrics on the PraNet test sets (thresholded Dice can hide a soft or noisy map)
        pm = per[per.subset.isin(PRANET)].groupby("run")[prob].mean().add_prefix("PraNet ").reset_index()
        w = w.merge(pm, on="run", how="left")
    w = w[["run", "label", "seed", "best_epoch", "epochs_run", "train_h"] + [k for k in keep if k in w]
          + [c for c in w.columns if c.startswith("PraNet ")]]
    write_table(w.sort_values(["label", "seed"]).round(4), out, "table_s5_runs",
                "Supplementary Table S5. Run-level Dice and the epoch selected by early stopping")
    rows = []
    m = w[w.run.str.contains("_mitb2_")]
    for k in [k for k in keep if k in m]:
        rho, p = stats.spearmanr(m["best_epoch"], m[k])
        rows.append({"runs": "all MiT-B2 runs", "Dice on": k, "n runs": len(m), "spearman_rho": rho, "p": p})
    write_table(pd.DataFrame(rows).round(4), out, "table_s5b_epoch_vs_dice",
                "Supplementary: Spearman correlation between selected epoch and run-level Dice")


def table_polypgen_centres(per, out):
    """Supplementary Table S2: Dice per PolypGen centre (mean ± SD over seeds)."""
    d = per[(per.encoder == "mit_b2") & np.isclose(per.tau, 0.25) & per.subset.isin(POLYPGEN)]
    if d.empty:
        return
    rm = d.groupby(["freq", "seed", "subset"])["dice"].mean().reset_index()
    rows = []
    for f in MAIN + [x for x in ABL if x not in MAIN]:
        g = rm[rm.freq == f]
        if g.empty:
            continue
        row = {"Configuration": NAMES[f]}
        for c in POLYPGEN:
            row[c.replace("PolypGen-", "")] = fmt_ms(g[g.subset == c].sort_values("seed")["dice"].values)
        row["n images"] = int(d[(d.freq == f) & (d.seed == d.seed.min())].shape[0])
        rows.append(row)
    write_table(pd.DataFrame(rows), out, "table_s2_polypgen_centres", "Table S2. Dice per PolypGen centre")


def table_encoder_generality(per, out):
    d = per[(per.encoder == "tu-pvt_v2_b2") | ((per.encoder == "mit_b2") & np.isclose(per.tau, 0.25))]
    d = d[d.freq.isin(["none", "afg_cs", "ffe"])]
    rm = d.groupby(["label", "freq", "tau", "encoder", "seed", "run", "subset"])["dice"].mean().reset_index()
    rm = add_group_means(rm, "dice")
    rows = []
    for (enc, f), g in rm.groupby(["encoder", "freq"]):
        rows.append({"Encoder": "PVTv2-B2" if "pvt" in enc else "MiT-B2", "Configuration": NAMES[f],
                     **{c: fmt_ms(g[g.subset == c].dice) for c in ["Seen", "Unseen", "External"]}})
    write_table(pd.DataFrame(rows), out, "table7_encoder_generality", "Table 7. Generality across encoders (Dice)")


def table_efficiency(eff_csv, out):
    if not eff_csv or not Path(eff_csv).exists():
        return
    e = pd.read_csv(eff_csv)
    e["Configuration"] = e["freq"].map(NAMES) + e["encoder"].map(lambda x: "" if x == "mit_b2" else " [PVTv2-B2]")
    keep = ["Configuration", "params_M", "decoder_params_M", "GMACs"] + [c for c in ("fps_fp32", "fps_fp16", "mem_fp16_MB", "gpu") if c in e]
    write_table(e[keep].round(3), out, "table1_configurations_cost", "Table 1. Parameters, GMACs and inference speed of the compared configurations")


def table_blank_frames(per_blank, diff, out):
    """Test images whose released reference mask is blank (no foreground pixel).

    Dice is degenerate on such frames (1 if nothing is predicted, 0 otherwise), so they are left out of every
    Dice-based analysis. Reported here instead: how many there are, and on what share of them each configuration
    predicts any polyp pixel (threshold 0.5), with the mean predicted foreground probability (= MAE on a blank mask).
    """
    cnt = diff.assign(blank=diff["area_frac"] <= 0).groupby("subset").agg(n_test=("blank", "size"), n_blank=("blank", "sum"))
    cnt = cnt.reset_index().rename(columns={"subset": "Test set", "n_test": "n test images", "n_blank": "n blank masks"})
    write_table(cnt, out, "table_s3_blank_masks", "Supplementary Table S3. Test images with a blank reference mask")
    print("[paper1] blank reference masks per test set:", dict(zip(cnt["Test set"], cnt["n blank masks"])))
    d = per_blank[(per_blank.encoder == "mit_b2") & np.isclose(per_blank.tau, 0.25)].copy()
    if d.empty:
        return
    d["alarm"] = (d["dice"] < 0.5).astype(float)  # Dice is exactly 0 (something predicted) or 1 (nothing) here
    rows, pairs = [], []
    by_run = d.groupby(["freq", "seed"]).agg(alarm=("alarm", "mean"), mae=("mae", "mean")).reset_index()
    img = d.groupby(["freq", "subset", "image_id"])["alarm"].mean().reset_index()
    wide = img.pivot_table(index=["subset", "image_id"], columns="freq", values="alarm")
    for f in MAIN + [x for x in ABL if x not in MAIN]:
        g = by_run[by_run.freq == f].sort_values("seed")
        if g.empty:
            continue
        row = {"Configuration": NAMES[f], "n frames": int(d[(d.freq == f) & (d.seed == g.seed.min())].shape[0]),
               "seeds": int(g.seed.nunique()), "frames with a predicted polyp (%)": fmt_ms(g.alarm.values, 1, 100),
               "mean foreground probability": fmt_ms(g.mae.values, 4)}
        if f != "none" and f in wide and "none" in wide:
            w = wide[[f, "none"]].dropna()
            t = paired_test(w["none"].values, w[f].values)
            lo, hi = bootstrap_ci(w[f].values - w["none"].values)
            row.update({"Δ vs baseline (pp)": round(100 * t["mean_diff"], 2), "95% CI (pp)": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                        "p": t["p"]})
            pairs.append(len(rows))
        rows.append(row)
    res = pd.DataFrame(rows)
    if pairs and "p" in res:
        ok = res["p"].notna()
        res.loc[ok, "p (Holm)"] = holm(res.loc[ok, "p"].values)
    write_table(res, out, "table_s4_blank_frame_alarms",
                "Supplementary Table S4. Polyp predictions on frames with a blank reference mask (seed mean ± SD)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--efficiency", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    per, summ = load_results(a.results)
    per = per[per.paper == 1].copy()
    per["label"] = label(per)
    write_table(summ, out, "runs_overview", "Finished runs")
    diff_csv = out / "difficulty.csv"
    diff = pd.read_csv(diff_csv, dtype={"image_id": str}) if diff_csv.exists() else compute_difficulty(a.data_root)
    diff["image_id"] = diff["image_id"].astype(str)
    diff.to_csv(diff_csv, index=False)
    # frames whose reference mask is blank are excluded from every Dice-based analysis (see table_blank_frames)
    per, per_blank = split_blank(per, blank_keys(diff))
    table_blank_frames(per_blank, diff, out)
    diff_pos = diff[diff["area_frac"] > 0].copy()
    table_main(per, out)
    fam = paired_family(per, ["ffe", "shg", "se", "fca", "afg_cs"], "none")
    write_table(fam.round(4), out, "table3_paired_tests", "Table 3. Image-level paired comparison with the baseline (seed-averaged)")
    table_full_metrics(per, out)
    table_ablation(per, out)
    difficulty_analysis(per, diff_pos, out)
    gate_analysis(per, diff_pos, out)
    table_encoder_generality(per, out)
    table_polypgen_centres(per, out)
    table_runs(per, summ, out)
    table_efficiency(a.efficiency, out)
    print(f"[paper1] tables and figures written to {out}")


if __name__ == "__main__":
    main()
