# %% [markdown]
# Schematic block and functional-flow diagrams for the book.
# No data and no training: these are reproducible architecture/flow figures.
#   python figures/diagrams.py        (CPU, seconds)
# Requirements: matplotlib.
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("figures"); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10})

def box(ax, x, y, w, h, label, fc="white", fs=10, bold=False, ec="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                 linewidth=1.3, edgecolor=ec, facecolor=fc))
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="black")

def arrow(ax, x1, y1, x2, y2, text="", rad=0.0, fs=8.5, dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                 linewidth=1.1, color="0.25", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2+dy, text, ha="center", fontsize=fs, color="0.2", style="italic")

def new(w=7.0, h=3.6, xlim=10, ylim=6):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, xlim); ax.set_ylim(0, ylim); ax.axis("off")
    return fig, ax

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1. GAN architecture -------------------------------------------------
fig, ax = new()
box(ax, 0.3, 2.5, 1.6, 1.0, "noise\nz ~ p(z)", fc="0.95")
box(ax, 2.6, 2.5, 1.8, 1.0, "Generator\nG", fc="0.88", bold=True)
box(ax, 5.1, 3.4, 1.8, 0.9, "real data\nx ~ p_data", fc="0.95")
box(ax, 5.1, 1.7, 1.8, 0.9, "synthetic\nx\u0302 = G(z)", fc="0.95")
box(ax, 7.6, 2.5, 2.0, 1.0, "Discriminator\n/ critic  D", fc="0.88", bold=True)
arrow(ax, 1.9, 3.0, 2.6, 3.0)
arrow(ax, 4.4, 3.0, 5.1, 2.15)       # G -> synthetic
arrow(ax, 6.9, 3.85, 7.6, 3.2)       # real -> D
arrow(ax, 6.9, 2.15, 7.6, 2.8)       # synth -> D
arrow(ax, 8.6, 2.5, 8.6, 1.2, "real / fake\nsignal", dy=-0.35, fs=8)
ax.add_patch(FancyArrowPatch((8.6, 1.15), (3.5, 2.45), arrowstyle="-|>", mutation_scale=12,
             linewidth=1.0, color="0.45", linestyle=(0,(4,3)), connectionstyle="arc3,rad=-0.25"))
ax.text(5.6, 0.75, "gradient to G (train generator to fool D)", ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("Generative adversarial network: generator and discriminator", fontsize=10.5)
save(fig, "fig_gan_architecture.png")

# 2. Conditional / auxiliary architecture -----------------------------
fig, ax = new()
box(ax, 0.3, 3.2, 1.5, 0.9, "noise z", fc="0.95")
box(ax, 0.3, 1.9, 1.5, 0.9, "label y", fc="0.95")
box(ax, 2.5, 2.5, 1.8, 1.2, "Generator\nG(z, y)", fc="0.88", bold=True)
box(ax, 5.0, 2.6, 1.7, 1.0, "x\u0302 (with y)", fc="0.95")
box(ax, 7.4, 2.5, 2.1, 1.2, "Discriminator\nD(x, y)", fc="0.88", bold=True)
box(ax, 7.4, 0.8, 2.1, 0.9, "aux. classifier\n(predict y)", fc="0.93")
arrow(ax, 1.8, 3.6, 2.5, 3.3); arrow(ax, 1.8, 2.35, 2.5, 2.8)
arrow(ax, 4.3, 3.1, 5.0, 3.1); arrow(ax, 6.7, 3.1, 7.4, 3.1)
arrow(ax, 8.45, 2.5, 8.45, 1.7)
ax.text(5.0, 0.4, "conditioning on y gives control over which class is generated; the auxiliary head is optional (AC-GAN)",
        ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("Conditional and auxiliary-classifier GAN", fontsize=10.5)
save(fig, "fig_conditional_architecture.png")

# 3. End-to-end pipeline ----------------------------------------------
fig, ax = new(w=7.6, h=2.8, xlim=11, ylim=4)
steps = [("raw flow\nrecords",0.3),("encode\n(Ch 6\u20137)",2.3),("generator\nG",4.3),
         ("decode +\nconstraints",6.3),("evaluate",8.6)]
for lab,x in steps:
    box(ax, x, 1.6, 1.7, 1.1, lab, fc="0.90", bold=(lab.startswith("generator")))
for i in range(len(steps)-1):
    arrow(ax, steps[i][1]+1.7, 2.15, steps[i+1][1], 2.15)
box(ax, 8.6, 0.1, 2.1, 0.9, "Fidelity \u00b7 Utility \u00b7 Privacy", fc="0.82", fs=9, bold=True)
arrow(ax, 9.45, 1.6, 9.45, 1.0)
ax.set_title("From raw records to a fidelity\u2013utility\u2013privacy evaluation", fontsize=10.5)
save(fig, "fig_pipeline.png")

# 4. Leakage-safe protocol --------------------------------------------
fig, ax = new(w=7.2, h=3.4, xlim=10, ylim=5)
box(ax, 0.3, 2.0, 1.8, 1.0, "all data", fc="0.95")
box(ax, 2.8, 3.2, 1.9, 0.95, "TRAIN", fc="0.88", bold=True)
box(ax, 2.8, 0.9, 1.9, 0.95, "TEST (untouched)", fc="0.88", bold=True, fs=9)
arrow(ax, 2.1, 2.7, 2.8, 3.6, "split FIRST", dy=0.2, fs=8)
arrow(ax, 2.1, 2.3, 2.8, 1.5)
box(ax, 5.3, 3.2, 2.1, 0.95, "fit encoders,\nresamplers, G", fc="0.93", fs=9)
box(ax, 5.3, 0.9, 2.1, 0.95, "apply fitted\ntransforms only", fc="0.93", fs=9)
arrow(ax, 4.7, 3.65, 5.3, 3.65); arrow(ax, 4.7, 1.37, 5.3, 1.37)
box(ax, 7.9, 2.0, 1.9, 1.0, "evaluate", fc="0.82", bold=True)
arrow(ax, 7.4, 3.65, 8.85, 3.0); arrow(ax, 7.4, 1.37, 8.85, 2.0)
ax.text(5.0, 0.2, "nothing is fitted on data assembled before the split \u2014 no leakage",
        ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("The leakage-safe evaluation protocol", fontsize=10.5)
save(fig, "fig_leakage_safe_protocol.png")

# 5. TSTR -------------------------------------------------------------
fig, ax = new(w=7.0, h=3.0, xlim=10, ylim=4)
box(ax, 0.3, 2.3, 2.0, 1.0, "synthetic\ntraining set", fc="0.90")
box(ax, 3.0, 2.3, 1.9, 1.0, "train\ndetector", fc="0.88", bold=True)
box(ax, 5.6, 2.3, 2.0, 1.0, "REAL\ntest set", fc="0.90")
box(ax, 5.6, 0.5, 2.0, 1.0, "macro-F1,\nrecall", fc="0.82", bold=True)
arrow(ax, 2.3, 2.8, 3.0, 2.8); arrow(ax, 4.9, 2.8, 5.6, 2.8, "apply", dy=0.15, fs=8)
arrow(ax, 6.6, 2.3, 6.6, 1.5)
ax.text(5.0, 0.0, "Train on Synthetic, Test on Real (TSTR): utility is measured on real data the generator never saw",
        ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("Measuring utility with TSTR", fontsize=10.5)
save(fig, "fig_tstr.png")

# 6. Membership inference ---------------------------------------------
fig, ax = new(w=7.0, h=3.0, xlim=10, ylim=4)
box(ax, 0.3, 2.6, 2.1, 1.0, "released\nsynthetic set", fc="0.90")
box(ax, 0.3, 0.7, 2.1, 1.0, "candidate record\n(member?)", fc="0.95")
box(ax, 3.3, 1.7, 2.2, 1.1, "distance-based\nattack", fc="0.88", bold=True)
box(ax, 6.3, 1.7, 2.3, 1.1, "member / non-\nmember score", fc="0.90")
box(ax, 6.3, 0.1, 2.3, 0.9, "attack AUC", fc="0.82", bold=True)
arrow(ax, 2.4, 2.9, 3.3, 2.5); arrow(ax, 2.4, 1.2, 3.3, 2.0)
arrow(ax, 5.5, 2.25, 6.3, 2.25); arrow(ax, 7.45, 1.7, 7.45, 1.0)
ax.text(4.8, -0.25, "AUC near 0.5 = little leakage; well above 0.5 = members are distinguishable",
        ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("Auditing privacy with a membership-inference attack", fontsize=10.5)
save(fig, "fig_membership_inference.png")

# 7. Federated setup --------------------------------------------------
fig, ax = new(w=7.0, h=3.2, xlim=10, ylim=4.2)
for i,(x,lab) in enumerate([(0.3,"Party A\n(local data)"),(0.3,"Party B"),(0.3,"Party C")]):
    y=3.0-i*1.25
    box(ax, 0.3, y, 2.0, 0.95, lab if i==0 else lab+"\n(local data)", fc="0.93", fs=8.5)
    arrow(ax, 2.3, y+0.47, 4.0, 2.1)
box(ax, 4.0, 1.6, 2.2, 1.1, "aggregate\nupdates", fc="0.88", bold=True)
box(ax, 6.9, 1.6, 2.6, 1.1, "shared generator\n(no raw data moves)", fc="0.90", fs=9)
arrow(ax, 6.2, 2.15, 6.9, 2.15)
ax.text(5.0, 0.4, "federated training: only model updates are shared, so each party's raw traffic stays local",
        ha="center", fontsize=8, style="italic", color="0.35")
ax.set_title("Federated generation across parties (non-IID data)", fontsize=10.5)
save(fig, "fig_federated.png")

# 8. Drift / retraining loop ------------------------------------------
fig, ax = new(w=7.0, h=3.4, xlim=10, ylim=4.4)
box(ax, 0.4, 2.6, 1.9, 1.0, "deployed\ndetector", fc="0.88", bold=True)
box(ax, 3.2, 2.6, 1.9, 1.0, "monitor\ndrift score", fc="0.90")
box(ax, 6.0, 2.6, 2.1, 1.0, "drift >\nthreshold?", fc="0.90")
box(ax, 6.0, 0.7, 2.1, 1.0, "retrain on\nfresh data", fc="0.88", bold=True)
arrow(ax, 2.3, 3.1, 3.2, 3.1); arrow(ax, 5.1, 3.1, 6.0, 3.1)
arrow(ax, 7.05, 2.6, 7.05, 1.7, "yes", dy=-0.3, fs=8)
ax.add_patch(FancyArrowPatch((6.0, 1.2), (1.35, 2.55), arrowstyle="-|>", mutation_scale=12,
             linewidth=1.0, color="0.45", connectionstyle="arc3,rad=0.3"))
ax.text(3.6, 1.15, "redeploy", fontsize=8, style="italic", color="0.35")
ax.text(8.15, 3.1, "no \u2192 keep", fontsize=8, style="italic", color="0.35")
ax.set_title("Deployment: drift monitoring and retraining loop", fontsize=10.5)
save(fig, "fig_drift_loop.png")

print("diagrams written:", sorted(p.name for p in OUT.glob("fig_*.png")))
