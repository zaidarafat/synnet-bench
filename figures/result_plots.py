# %% [markdown]
# Result-plot figures for the book, drawn from the chapter scripts' own outputs.
#
# This script DRAWS figures; it does not run experiments. First run the chapter
# scripts that produce the result JSON files (they need the NSL-KDD data at the path
# in each script's DATA variable), then run this script. Missing inputs are skipped
# with a message telling you which command to run.
#
#   # produce the inputs (NSL-KDD required; CPU):
#   python chapters/ch13_minority.py worker 0 2 && python chapters/ch13_minority.py worker 1 2 && python chapters/ch13_minority.py report
#   python chapters/ch21_scarcity.py
#   python chapters/ch20_privacy.py
#   python chapters/ch12_metrics.py
#   # then draw:
#   python figures/result_plots.py
#
# Requirements: matplotlib, numpy (pandas + synnet only for the class-distribution plot).
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"            # where chapter scripts write their *_results.json
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
DATA = ROOT / "data" / "nslkdd" / "KDDTrain+.txt"  # override if your NSL-KDD is stored elsewhere
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
GRAYS = ["0.15", "0.4", "0.6", "0.75"]
MARKERS = ["o", "s", "^", "D", "v", "x"]
made, skipped = [], []

def load(name):
    p = OUT / name
    if not p.exists(): return None
    return json.loads(p.read_text())

def _n_sort(key):
    try: return (0, int(key))
    except ValueError: return (1, 10**9)  # 'all' last

# --- Figure R1: NSL-KDD class distribution -----------------------------------
def fig_class_distribution():
    try:
        import sys; sys.path.insert(0, str(ROOT))
        from synnet.data import load_nslkdd
        X, y = load_nslkdd(DATA)
        import pandas as pd
        counts = pd.Series(y).value_counts()
        order = ["normal", "DoS", "Probe", "R2L", "U2R"]
        counts = counts.reindex([c for c in order if c in counts.index]).dropna()
    except Exception as e:
        skipped.append(("fig_result_class_distribution.png", f"needs NSL-KDD at DATA ({e.__class__.__name__})")); return
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.bar(range(len(counts)), counts.values, color="0.55", edgecolor="black", linewidth=0.8)
    ax.set_yscale("log"); ax.set_xticks(range(len(counts))); ax.set_xticklabels(counts.index)
    ax.set_ylabel("records (log scale)"); ax.set_title("NSL-KDD class distribution (KDDTrain+)")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{int(v):,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_result_class_distribution.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    made.append("fig_result_class_distribution.png")

# --- Figure R2: minority augmentation (ch13) ---------------------------------
def fig_ch13_minority():
    R = load("ch13_results.json")
    if R is None: skipped.append(("fig_result_minority_recall.png", "run ch13_minority.py worker/report")); return
    methods = ["none", "smote", "cwgan", "ros"]
    labels = {"none": "no augmentation", "smote": "SMOTE", "cwgan": "conditional WGAN-GP", "ros": "random oversample"}
    ns = sorted({k.split("/")[1] for k in R}, key=_n_sort)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for j, m in enumerate([m for m in methods if any(k.startswith(m + "/") for k in R)]):
        xs, ys, es = [], [], []
        for i, n in enumerate(ns):
            rows = R.get(f"{m}/{n}")
            if not rows: continue
            vals = [r["r2l_recall"] for r in rows]
            xs.append(i); ys.append(np.mean(vals)); es.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
        ax.errorbar(xs, ys, yerr=es, marker=MARKERS[j % len(MARKERS)], color=GRAYS[j % len(GRAYS)],
                    capsize=3, linewidth=1.3, label=labels.get(m, m))
    ax.set_xticks(range(len(ns))); ax.set_xticklabels(ns)
    ax.set_xlabel("minority (R2L) training records, n"); ax.set_ylabel("R2L recall (mean \u00b1 sd)")
    ax.set_title("Minority augmentation: R2L recall vs available data")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_result_minority_recall.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    made.append("fig_result_minority_recall.png")

# --- Figure R3: information bound / oracle (ch21, exp21_2) --------------------
def fig_ch21_bound():
    R = load("ch21_results.json")
    if R is None or "exp21_2" not in R: skipped.append(("fig_result_information_bound.png", "run ch21_scarcity.py")); return
    E = R["exp21_2"]; ns = sorted(E, key=_n_sort)
    series = {"none": "no augmentation", "smote": "SMOTE", "gmm": "fitted generator (GMM)", "true": "real extra data (oracle)"}
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for j, k in enumerate(series):
        xs = [int(n) for n in ns]; ys = [E[n][k]["bacc"][0] for n in ns]; es = [E[n][k]["bacc"][1] for n in ns]
        ls = "--" if k == "true" else "-"
        ax.errorbar(xs, ys, yerr=es, marker=MARKERS[j % len(MARKERS)], color=GRAYS[j % len(GRAYS)],
                    linestyle=ls, capsize=3, linewidth=1.3, label=series[k])
    ax.set_xscale("log"); ax.set_xlabel("real minority records, n (log)"); ax.set_ylabel("balanced accuracy")
    ax.set_title("Augmentation cannot beat real data (controlled problem)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_result_information_bound.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    made.append("fig_result_information_bound.png")

# --- Figure R4: privacy audit (ch20) -----------------------------------------
def fig_ch20_privacy():
    R = load("ch20_results.json")
    if R is None: skipped.append(("fig_result_privacy_auc.png", "run ch20_privacy.py")); return
    kinds = [k for k in ["smote", "copula", "tvae"] if k in R]
    means = [np.mean([r["attack_auc"] for r in R[k]]) for k in kinds]
    sds = [np.std([r["attack_auc"] for r in R[k]], ddof=1) if len(R[k]) > 1 else 0 for k in kinds]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.bar(range(len(kinds)), means, yerr=sds, capsize=4, color="0.6", edgecolor="black", linewidth=0.8)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1); ax.text(len(kinds)-0.5, 0.505, "chance (0.5)", fontsize=8, ha="right")
    ax.set_xticks(range(len(kinds))); ax.set_xticklabels([k.upper() if k=="tvae" else k.capitalize() for k in kinds])
    ax.set_ylabel("membership-inference AUC"); ax.set_ylim(0.45, max(0.7, max(means)+0.1))
    ax.set_title("Privacy audit: membership-inference AUC by generator")
    fig.tight_layout(); fig.savefig(FIG / "fig_result_privacy_auc.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    made.append("fig_result_privacy_auc.png")

# --- Figure R5: fidelity vs copying (ch12) -----------------------------------
def fig_ch12_metrics():
    R = load("ch12_results.json")
    if R is None: skipped.append(("fig_result_fidelity_copy.png", "run ch12_metrics.py")); return
    cases = list(R.keys())
    def mean_of(case, key):
        rows = R[case]; vals = [r[key] for r in rows if key in r]
        return float(np.mean(vals)) if vals else np.nan
    mmd = [mean_of(c, "mmd_median") for c in cases]
    copies = [mean_of(c, "exact_copies") for c in cases]
    if all(np.isnan(mmd)) and all(np.isnan(copies)):
        skipped.append(("fig_result_fidelity_copy.png", "ch12 result keys not recognised")); return
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(len(cases)); w = 0.4
    ax.bar(x - w/2, mmd, w, label="MMD\u00b2 (fidelity gap)", color="0.35", edgecolor="black", linewidth=0.7)
    ax2 = ax.twinx()
    ax2.bar(x + w/2, copies, w, label="exact-copy share (privacy)", color="0.7", edgecolor="black", linewidth=0.7)
    ax.set_xticks(x); ax.set_xticklabels(cases, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MMD\u00b2"); ax2.set_ylabel("exact-copy share")
    ax.set_title("Evaluating synthetic tables: fidelity gap and copying")
    h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig_result_fidelity_copy.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    made.append("fig_result_fidelity_copy.png")

for f in (fig_class_distribution, fig_ch13_minority, fig_ch21_bound, fig_ch20_privacy, fig_ch12_metrics):
    try: f()
    except Exception as e:
        skipped.append((f.__name__, f"error: {e.__class__.__name__}: {e}"))

print("Figures written:")
for m in made: print("  +", m)
print("Skipped (input not found or error):")
for name, why in skipped: print(f"  - {name}: {why}")
