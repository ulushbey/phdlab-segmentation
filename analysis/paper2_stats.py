"""All tables and figures of Paper 2 from finished runs.

    python -m analysis.paper2_stats --results results [more folders] \
        --efficiency results/efficiency_p2.csv --out results/analysis_p2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from . import plotting as P
from .common import bootstrap_ci, fmt_ms, holm, load_results, paired_test, write_table

ENC = {"resnet50": "ResNet-50", "mit_b2": "MiT-B2", "tu-pvt_v2_b2": "PVTv2-B2", "tu-convnext_tiny": "ConvNeXt-T"}
DEC = {"unet": "U-Net", "fpn": "FPN", "segformer": "All-MLP", "upernet": "UPerNet", "emcad": "EMCAD",
       "gcascade": "G-CASCADE", "phd": "PHD"}
DATA = {"isic2018": "ISIC 2018", "busi": "BUSI", "glas": "GlaS"}
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}  # Demsar (2006)


def is_main(df):
    return (~df.no_dec_proj) & (~df.no_skip_proj) & (~df.no_bridge) & (df.fusion_convs == 2) & (df.ladder == "pow2") & (df["head"] == "h4")


def ablation_label(r):
    if r.get("deep_supervision", False) == True:  # noqa: E712 (NaN for runs made before the option existed)
        return "deep supervision"
    if r.no_dec_proj:
        return "− decoder-path projection"
    if r.no_skip_proj:
        return "− skip projection"
    if r.no_bridge:
        return "− bridge"
    if r.fusion_convs != 2:
        return f"{r.fusion_convs} conv fusion"
    if r.ladder != "pow2":
        return f"ladder = {r.ladder}"
    if r["head"] != "h4":
        return "full-resolution head"
    return "PHD (full)"


def run_table(per):
    """One row per run with the mean of each metric over all test images of that dataset."""
    m = [c for c in ("dice", "iou", "hd95", "nsd") if c in per]
    return per.groupby(["dataset", "encoder", "decoder", "seed", "run", "abl"])[m].mean().reset_index()


def table_grid(runs, out, metric="dice", digits=3, name="table3_grid_dice", title="Table 3. Dice (mean ± SD over seeds)"):
    rows = []
    for ds in DATA:
        for enc in ENC:
            g = runs[(runs.dataset == ds) & (runs.encoder == enc) & (runs.abl == "PHD (full)")]
            if g.empty:
                continue
            row = {"Dataset": DATA[ds], "Encoder": ENC[enc]}
            for dec in DEC:
                gg = g[g.decoder == dec]
                if not gg.empty:
                    row[DEC[dec]] = fmt_ms(gg.sort_values("seed")[metric].values, digits)
            rows.append(row)
    return write_table(pd.DataFrame(rows), out, name, title)


def omega_sq_partial(ss, df_eff, ms_err, n):
    return (df_eff * (ss / df_eff - ms_err)) / (ss + (n - df_eff) * ms_err)


def anova_tables(runs, out):
    main = runs[runs.abl == "PHD (full)"].copy()
    # keep a balanced design: datasets with >= 2 encoders and >= 2 decoders, and only
    # encoder-decoder cells that exist in every retained dataset
    ok = [ds for ds, d in main.groupby("dataset") if d.encoder.nunique() >= 2 and d.decoder.nunique() >= 2]
    main = main[main.dataset.isin(ok)]
    cells = main.groupby(["encoder", "decoder"]).dataset.nunique()
    keep = cells[cells == len(ok)].index
    main = main[main.set_index(["encoder", "decoder"]).index.isin(keep)].copy()
    if main.empty:
        print("[anova] not enough runs for the ANOVA yet")
        return None, None
    rows = []
    for ds, d in main.groupby("dataset"):
        fit = smf.ols("dice ~ C(encoder) * C(decoder)", data=d).fit()
        tab = sm.stats.anova_lm(fit, typ=2)
        ms_err = tab.loc["Residual", "sum_sq"] / tab.loc["Residual", "df"]
        ss_tot = tab["sum_sq"].sum()
        for term in ("C(encoder)", "C(decoder)", "C(encoder):C(decoder)", "Residual"):
            ss, df_ = tab.loc[term, "sum_sq"], tab.loc[term, "df"]
            rows.append({"Dataset": DATA[ds], "Term": term.replace("C(", "").replace(")", "").replace(":", " × "),
                         "df": int(df_), "F": tab.loc[term, "F"], "p": tab.loc[term, "PR(>F)"],
                         "share of variance (η²)": ss / ss_tot,
                         "partial ω²": np.nan if term == "Residual" else omega_sq_partial(ss, df_, ms_err, len(d))})
    # pooled over datasets: Dice standardised within dataset
    main["dice_z"] = main.groupby("dataset")["dice"].transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    formula = "dice_z ~ C(dataset) * C(encoder) * C(decoder)" if main.dataset.nunique() > 1 else "dice_z ~ C(encoder) * C(decoder)"
    fit = smf.ols(formula, data=main).fit()
    tab = sm.stats.anova_lm(fit, typ=2)
    ss_tot = tab["sum_sq"].sum()
    ms_err = tab.loc["Residual", "sum_sq"] / tab.loc["Residual", "df"]
    pooled = []
    for term in tab.index:
        ss, df_ = tab.loc[term, "sum_sq"], tab.loc[term, "df"]
        pooled.append({"Term": term.replace("C(", "").replace(")", "").replace(":", " × "), "df": int(df_),
                       "F": tab.loc[term, "F"], "p": tab.loc[term, "PR(>F)"], "share of variance (η²)": ss / ss_tot,
                       "partial ω²": np.nan if term == "Residual" else omega_sq_partial(ss, df_, ms_err, len(main))})
    t5 = write_table(pd.DataFrame(rows).round(4), out, "table5_anova_by_dataset", "Table 5a. Two-way ANOVA per dataset (unit = training run)")
    t5b = write_table(pd.DataFrame(pooled).round(4), out, "table5b_anova_pooled", "Table 5b. Pooled ANOVA, Dice standardised within dataset")
    # Figure 3: variance shares per dataset
    P.setup()
    terms = ["encoder", "decoder", "encoder × decoder", "Residual"]
    present = [ds for ds in DATA.values() if ds in set(t5.Dataset)]
    fig, axes = P.plt.subplots(1, len(present), figsize=(2.3 * len(present) + 0.8, 1.9), sharex=True, sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), present):
        s = t5[t5.Dataset == ds].set_index("Term").reindex(terms)
        colors = [P.SERIES[0]] * 3 + [P.NEUTRAL]
        ax.barh(range(len(terms))[::-1], 100 * s["share of variance (η²)"].values, color=colors, height=0.6)
        ax.set_yticks(range(len(terms))[::-1], ["encoder", "decoder", "enc. × dec.", "seed (residual)"])
        ax.set_title(ds, fontsize=8)
        ax.set_xlabel("share of variance (%)")
    P.save(fig, out, "figure3_variance_decomposition")
    return t5, t5b


def friedman_cd(runs, out):
    main = runs[runs.abl == "PHD (full)"]
    m = main.groupby(["dataset", "encoder", "decoder"])["dice"].mean().unstack("decoder")
    counts = m.notna().sum()
    decs = [d for d in DEC if d in m.columns and counts[d] == counts.max()]
    m = m[decs].dropna()
    if len(m) < 2 or len(decs) < 2:
        print("[friedman] not enough complete blocks yet")
        return None
    ranks = m.rank(axis=1, ascending=False)
    avg = ranks.mean().sort_values()
    k, n = len(decs), len(m)
    chi = stats.friedmanchisquare(*[m[d].values for d in decs]) if k >= 3 and n >= 2 else None
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6.0 * n))
    res = pd.DataFrame({"Decoder": [DEC[d] for d in avg.index], "mean rank": avg.values.round(3)})
    res["Friedman χ²"] = chi.statistic if chi else np.nan
    res["Friedman p"] = chi.pvalue if chi else np.nan
    res["Nemenyi CD (α=0.05)"] = cd
    res["blocks (dataset × encoder)"] = n
    write_table(res.round(4), out, "table6a_friedman", "Table 6a. Friedman test and mean ranks of decoders")
    # Figure 4: critical-difference diagram
    P.setup()
    fig, ax = P.plt.subplots(figsize=(4.6, 1.5))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.hlines(0.8, lo, hi, color=P.INK2, lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.78, 0.82, color=P.INK2, lw=0.8)
        ax.text(t, 0.88, str(t), ha="center", fontsize=7, color=P.INK2)
    for i, (dec, rk) in enumerate(avg.items()):
        y = 0.6 - 0.14 * (i % 4)
        ax.plot([rk, rk], [0.8, y], color=P.INK, lw=0.8)
        ax.text(rk, y - 0.06, f"{DEC[dec]} ({rk:.2f})", ha="center", va="top", fontsize=7)
    if np.isfinite(cd):
        ax.plot([lo, lo + cd], [0.97, 0.97], color=P.INK, lw=1.5)
        ax.text(lo + cd / 2, 0.99, "CD", ha="center", va="bottom", fontsize=7)
        # cliques: groups whose rank range is below CD
        vals = avg.values
        y = 0.72
        for i in range(k):
            j = max(jj for jj in range(i, k) if vals[jj] - vals[i] < cd)
            if j > i:
                ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color=P.SERIES[0], lw=2.5)
                y -= 0.04
    P.save(fig, out, "figure4_critical_difference")
    return res


def phd_pairwise(per, out):
    main = per[per.abl == "PHD (full)"]
    avg = main.groupby(["dataset", "encoder", "decoder", "subset", "image_id"])["dice"].mean().reset_index()
    rows = []
    for (ds, enc), g in avg.groupby(["dataset", "encoder"]):
        w = g.pivot_table(index=["subset", "image_id"], columns="decoder", values="dice")
        if "phd" not in w:
            continue
        for other in [d for d in DEC if d != "phd" and d in w]:
            ww = w[["phd", other]].dropna()
            t = paired_test(ww[other].values, ww["phd"].values)
            lo, hi = bootstrap_ci(ww["phd"].values - ww[other].values)
            rows.append({"Dataset": DATA[ds], "Encoder": ENC[enc], "PHD vs": DEC[other], "n": t["n"],
                         "ΔDice (pp)": 100 * t["mean_diff"], "95% CI (pp)": f"[{100 * lo:.2f}, {100 * hi:.2f}]",
                         "r_rb": t["r_rb"], "p": t["p"]})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p (Holm)"] = holm(res["p"].fillna(1).values)
    write_table(res.round(4), out, "table6b_phd_pairwise", "Table 6b. PHD versus each decoder, image-level paired tests (seed-averaged)")
    if not res.empty:  # manuscript layout: one row per dataset x encoder, one column per competitor
        res["cell"] = res.apply(lambda r: f"{r['ΔDice (pp)']:+.2f} ({r['p (Holm)']:.3g})", axis=1)
        mat = res.pivot_table(index=["Dataset", "Encoder"], columns="PHD vs", values="cell", aggfunc="first")
        mat = mat[[c for c in ("U-Net", "FPN", "All-MLP", "UPerNet") if c in mat.columns]]
        write_table(mat.reset_index(), out, "table6b_phd_pairwise_matrix",
                    "Table 6b (manuscript layout). PHD minus competitor, ΔDice in pp (Holm-adjusted p)")


def mismatch_did(per, out):
    """Direct test of the channel-mismatch hypothesis: does a decoder gain more over U-Net with a
    transformer encoder (mean of MiT-B2 and PVTv2-B2) than with ResNet-50? Image-level
    difference-in-differences on seed-averaged Dice."""
    main = per[per.abl == "PHD (full)"]
    avg = main.groupby(["dataset", "encoder", "decoder", "subset", "image_id"])["dice"].mean().reset_index()
    rows = []
    for ds, g in avg.groupby("dataset"):
        w = g.pivot_table(index=["subset", "image_id"], columns=["encoder", "decoder"], values="dice")
        trans = [e for e in ("mit_b2", "tu-pvt_v2_b2") if (e, "unet") in w.columns]
        if ("resnet50", "unet") not in w.columns or not trans:
            continue
        for dec in [d for d in DEC if d != "unet"]:
            need = [("resnet50", dec), ("resnet50", "unet")] + [(e, dec) for e in trans] + [(e, "unet") for e in trans]
            if not all(c in w.columns for c in need):
                continue
            ww = w[need].dropna()
            gap_t = np.mean([(ww[(e, dec)] - ww[(e, "unet")]).values for e in trans], axis=0)
            gap_c = (ww[("resnet50", dec)] - ww[("resnet50", "unet")]).values
            t = paired_test(gap_c, gap_t)
            lo, hi = bootstrap_ci(gap_t - gap_c)
            rows.append({"Dataset": DATA[ds], "Decoder vs U-Net": DEC[dec], "n": t["n"],
                         "gain, transformer (pp)": 100 * float(np.mean(gap_t)), "gain, ResNet-50 (pp)": 100 * float(np.mean(gap_c)),
                         "difference (pp)": 100 * t["mean_diff"], "95% CI (pp)": f"[{100 * lo:.2f}, {100 * hi:.2f}]",
                         "r_rb": t["r_rb"], "p": t["p"]})
    res = pd.DataFrame(rows)
    if res.empty:
        print("[mismatch] not enough runs yet")
        return
    res["p (Holm)"] = holm(res["p"].fillna(1).values)
    write_table(res.round(4), out, "table6c_mismatch_did",
                "Table 6c. Gain over U-Net with transformer vs CNN encoders (image-level difference-in-differences)")


def ablation_tables(per, runs, out):
    a = runs[(runs.encoder == "mit_b2") & (runs.decoder == "phd") & runs.dataset.isin(["busi", "glas"])]
    if a.abl.nunique() < 2:
        return
    rows = []
    for (ds, lab), g in a.groupby(["dataset", "abl"]):
        rows.append({"Dataset": DATA[ds], "Variant": lab, "Dice": fmt_ms(g.dice), "HD95": fmt_ms(g.hd95, 2), "NSD": fmt_ms(g.nsd),
                     "seeds": g.seed.nunique()})
    # image-level paired test against the full PHD (seed-averaged)
    p = per[(per.encoder == "mit_b2") & (per.decoder == "phd") & per.dataset.isin(["busi", "glas"])]
    avg = p.groupby(["dataset", "abl", "subset", "image_id"])["dice"].mean().reset_index()
    tests = []
    for ds, g in avg.groupby("dataset"):
        w = g.pivot_table(index=["subset", "image_id"], columns="abl", values="dice")
        for lab in [c for c in w.columns if c != "PHD (full)"]:
            ww = w[["PHD (full)", lab]].dropna()
            t = paired_test(ww["PHD (full)"].values, ww[lab].values)
            lo, hi = bootstrap_ci(ww[lab].values - ww["PHD (full)"].values)
            tests.append({"Dataset": DATA[ds], "Variant": lab, "ΔDice vs full (pp)": 100 * t["mean_diff"],
                          "95% CI (pp)": f"[{100 * lo:.2f}, {100 * hi:.2f}]", "p": t["p"]})
    tt = pd.DataFrame(tests)
    if not tt.empty:
        tt["p (Holm)"] = holm(tt["p"].fillna(1).values)
    res = pd.DataFrame(rows).merge(tt, on=["Dataset", "Variant"], how="left")
    write_table(res.round(4), out, "table7_phd_ablation", "Table 7. PHD component ablation (MiT-B2)")
    if tt.empty:
        return
    P.setup()
    labs = [l for l in tt.Variant.unique()]
    fig, ax = P.plt.subplots(figsize=(4.6, 0.32 * len(labs) + 0.8))
    for k, ds in enumerate(["BUSI", "GlaS"]):
        s = tt[tt.Dataset == ds].set_index("Variant").reindex(labs)
        ci = s["95% CI (pp)"].str.strip("[]").str.split(",", expand=True).astype(float)
        y = np.arange(len(labs)) + (k - 0.5) * 0.25
        ax.errorbar(s["ΔDice vs full (pp)"], y, xerr=[s["ΔDice vs full (pp)"] - ci[0], ci[1] - s["ΔDice vs full (pp)"]],
                    fmt="o", color=P.SERIES[k], ms=4, lw=1.5, capsize=0, label=ds)
    ax.axvline(0, color=P.AXIS, lw=0.8)
    ax.set_yticks(range(len(labs)), labs)
    ax.invert_yaxis()
    ax.set_xlabel("ΔDice versus full PHD (pp), 95% bootstrap CI")
    ax.legend(loc="lower right")
    P.save(fig, out, "figure5_ablation")


def figure_grid(runs, out):
    main = runs[runs.abl == "PHD (full)"]
    P.setup()
    fig, axes = P.plt.subplots(1, len(DATA), figsize=(7.2, 2.3))
    for ax, ds in zip(np.atleast_1d(axes), DATA):
        d = main[main.dataset == ds]
        decs = [x for x in DEC if x in d.decoder.unique()]
        encs = [e for e in ENC if e in d.encoder.unique()]
        for k, enc in enumerate(encs[:3]):
            s = d[d.encoder == enc].groupby("decoder")["dice"].agg(["mean", "std"]).reindex(decs)
            x = np.arange(len(decs)) + (k - 1) * 0.18
            ax.errorbar(x, s["mean"], yerr=s["std"], fmt="o", color=P.SERIES[k], ms=4.5, lw=1.5, capsize=0, label=ENC[enc])
        ax.set_xticks(range(len(decs)), [DEC[x] for x in decs])
        ax.set_title(DATA[ds], fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("Dice (mean ± SD over 3 seeds)")
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    P.save(fig, out, "figure2_grid")


def table_efficiency(eff_csv, out):
    if not eff_csv or not Path(eff_csv).exists():
        return
    e = pd.read_csv(eff_csv)
    e["Encoder"] = e.encoder.map(ENC)
    e["Decoder"] = e.decoder.map(DEC)
    keep = ["Encoder", "Decoder", "params_M", "decoder_params_M", "GMACs"] + [c for c in ("fps_fp32", "fps_fp16", "gpu") if c in e]
    write_table(e[keep].round(3), out, "table2_configurations_cost", "Table 2. Parameters, GMACs and speed of the encoder-decoder pairs (256 × 256)")


def table_blank_masks(data_root, out):
    """Count test images whose reference mask has no foreground pixel (none expected in Paper 2)."""
    from phdlab.data import load_index, read_mask
    rows = []
    for key in ("isic2018", "busi", "glas"):
        try:
            idx = load_index(data_root, key)
        except FileNotFoundError:
            continue
        te = idx[idx.split == "test"]
        n_blank = sum(int(read_mask(r["mask"], r.mask_mode).sum() == 0) for _, r in te.iterrows())
        rows.append({"Dataset": key, "n test images": len(te), "n blank masks": n_blank})
    if rows:
        write_table(pd.DataFrame(rows), out, "data_blank_masks", "Test images with a blank reference mask")
        print("[paper2] blank reference masks:", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--efficiency", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.data_root:
        table_blank_masks(a.data_root, out)
    per, summ = load_results(a.results)
    per = per[per.paper == 2].copy()
    per["abl"] = per.apply(ablation_label, axis=1)
    write_table(summ, out, "runs_overview", "Finished runs")
    runs = run_table(per)
    table_grid(runs, out)
    if "hd95" in runs:
        table_grid(runs, out, "hd95", 2, "table4_grid_hd95", "Table 4a. HD95 in pixels (mean ± SD)")
        table_grid(runs, out, "nsd", 3, "table4_grid_nsd", "Table 4b. NSD at 2 px (mean ± SD)")
    figure_grid(runs, out)
    anova_tables(runs, out)
    friedman_cd(runs, out)
    phd_pairwise(per, out)
    mismatch_did(per, out)
    ablation_tables(per, runs, out)
    table_efficiency(a.efficiency, out)
    print(f"[paper2] tables and figures written to {out}")


if __name__ == "__main__":
    main()
