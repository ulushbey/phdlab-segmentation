"""Paper 1 sensitivity analysis: does the loss of the frequency modules survive a fixed 80-epoch budget?

Reads the runs made by `python -m phdlab.runqueue --paper 1 --sensitivity` (names ending in `_fix80`). Each run was
tested with its best-on-validation weights (per_image.csv) and with its last-epoch weights (per_image_last.csv).
For both, FFE and AFG-CS are compared with the baseline exactly as in Table 3 (seed-averaged images, Wilcoxon
signed-rank test, bootstrap interval, Holm correction), with the blank PolypGen frames excluded.

    python -m analysis.paper1_sensitivity --results results_sensitivity --difficulty analysis_p1/difficulty.csv --out analysis_p1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .common import POLYPGEN, SEEN, UNSEEN, blank_keys, split_blank, write_table
from .paper1_stats import NAMES, paired_family

GROUPS = {"Seen": SEEN, "Unseen": UNSEEN, "BKAI-IGH": ["BKAI-IGH"], "PolypGen": POLYPGEN}


def load(roots, tag):
    per, runs = {"best": [], "last": []}, []
    for root in roots:
        for summ in sorted(Path(root).rglob("summary.json")):
            s = json.loads(summ.read_text())
            if not s["run"].endswith("_" + tag):
                continue
            for sel, fname in (("best", "per_image.csv"), ("last", "per_image_last.csv")):
                f = summ.parent / fname
                if f.exists():
                    per[sel].append(pd.read_csv(f, dtype={"image_id": str}))
            runs.append({"run": s["run"], "selected epoch": s["best_epoch"] + 1, "epochs run": s["epochs_run"],
                         "train h": round(s["train_seconds"] / 3600, 2)})
    if not runs:
        raise SystemExit(f"no runs ending in _{tag} under {roots}")
    per = {k: pd.concat(v, ignore_index=True).drop_duplicates(["run", "subset", "image_id"]) for k, v in per.items() if v}
    return per, pd.DataFrame(runs)


def group_dice(per):
    rows = []
    for (freq, seed), g in per.groupby(["freq", "seed"]):
        for name, members in GROUPS.items():
            sub = g[g.subset.isin(members)]
            if len(sub):  # unweighted mean of the test-set means, as in Table 2
                rows.append({"freq": freq, "seed": seed, "group": name, "dice": sub.groupby("subset")["dice"].mean().mean()})
    r = pd.DataFrame(rows)
    t = r.groupby(["freq", "group"])["dice"].agg(["mean", "std"]).reset_index()
    t["Dice"] = t.apply(lambda x: f"{x['mean']:.3f} ± {x['std']:.3f}", axis=1)
    t["Configuration"] = t["freq"].map(NAMES)
    return t.pivot(index="Configuration", columns="group", values="Dice")[list(GROUPS)].reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--difficulty", required=True, help="difficulty.csv written by analysis.paper1_stats")
    ap.add_argument("--tag", default="fix80")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per, runs = load(a.results, a.tag)
    diff = pd.read_csv(a.difficulty, dtype={"image_id": str})
    keys = blank_keys(diff)
    write_table(runs, out, "table_s8_sensitivity_runs", "Sensitivity runs (80 epochs, no early stopping)")
    fams, dice = [], []
    for sel, p in per.items():
        p, _ = split_blank(p, keys)
        f = paired_family(p, ["ffe", "afg_cs"], "none")
        f.insert(0, "Weights", "best on validation" if sel == "best" else "last epoch")
        fams.append(f)
        g = group_dice(p)
        g.insert(0, "Weights", "best on validation" if sel == "best" else "last epoch")
        dice.append(g)
    fam = pd.concat(fams, ignore_index=True)
    write_table(fam.round(4), out, "table_s8_sensitivity_paired",
                "Sensitivity: image-level comparison with the baseline after 80 epochs without early stopping")
    write_table(pd.concat(dice, ignore_index=True), out, "table_s8_sensitivity_dice",
                "Sensitivity: Dice by test group (seed mean ± SD)")
    show = fam[["Weights", "Configuration", "Test group", "ΔDice (pp)", "95% CI (pp)", "p (Holm)"]]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
