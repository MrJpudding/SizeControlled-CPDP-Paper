"""Build the manuscript figures from the archived evidence tables.

Run from the repository root:  python -X utf8 -B make_figures.py

All figures share one restrained palette (a blue lightness ramp, one warm accent, greys);
see the constants below for what each colour means.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"
OUT = ROOT / "figures"
PREVIEW = ROOT / "figures" / "preview"
OUT.mkdir(exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)

# One palette for every figure: a blue lightness ramp, one warm accent, and greys.
# Colour carries the same meaning throughout:
#   blue ramp   the ordered stages A > E > B (darker = larger population), and the default series
#   accent      the assigned pairs C, and whatever runs against the default (a reversal, an exception)
#   greys       context: guides, connectors, and categories that carry no ordering
BLUE, MID, LIGHT = "#1F4E79", "#5B8DB8", "#A8C6DF"
RED, ROSE = "#C8553D", "#F3D9D0"
INK, GREY, SILVER, PALE = "#1B1919", "#6E6E6E", "#A6A6A6", "#F3F3F3"
STAGE = {"A": BLUE, "E": MID, "B": LIGHT, "C": RED}


def tint(colour, w=.6):
    """Mix a colour with white (w = share of white)."""
    rgb = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(rgb + (1 - rgb) * w)

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8.5, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def tag(ax, letter, title="", x=0.0, y=1.04):
    """Nature-style panel label: bold lower-case letter, plain title."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="left", va="bottom")
    if title:
        ax.text(x + 0.075, y + 0.005, title, transform=ax.transAxes, fontsize=9.5,
                ha="left", va="bottom")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(PREVIEW / f"{name}.png", dpi=150)
    plt.close(fig)


NAMES = {
    "ManualDown_Size": "Size", "SingleMetric_Complexity": "Complexity",
    "TargetOnly_MeanRank": "Target mean rank", "CLAMI": "CLAMI",
    "HDP_Random_LR": "Random LR", "HDP_Random_SignFlip_LR": "Random SignFlip LR",
    "HDP_Spearman": "Spearman", "HDP_Construct": "Construct", "HDP_PCA": "PCA",
    "HDP_CORAL": "CORAL", "HDP_TCA": "TCA", "HDP_SizeResidual_TCA": "SizeResidual TCA",
    "HDP_KS_Nam": "KS", "HDP_FeSCH": "FeSCH", "HDP_CCA_Plus": "CCA Plus",
    "HDP_CTKCCA_Fixed": "CTKCCA Fixed", "HDP_HDA_2018": "HDA", "HDP_MVSE_2019": "MVSE",
    "HDP_KSETE_2021": "KSETE", "HDP_DTRMM_2023": "DTRMM", "HDP_OT_EGW_2023": "OT-EGW",
    "HDP_ENTL_2023": "ENTL", "HDP_JIFA_2024": "JIFA", "HDP_MNAFM_2025": "MNAFM",
    "HDP_PEAPOD_2025": "PEAPOD", "HDP_FD_HDP_2026": "FD-HDP",
    "HDP_TSEL_2019": "TSEL proxy", "HDP_FedCPDP_2026": "FedCPDP proxy",
}


# ---------------------------------------------------------------- Figure 1
def fig_example():
    pos = np.array([100, 200, 300, 400, 810, 900])
    neg = np.array([20, 40, 98, 202, 295, 402])
    titles = ["Full release, $A$", "Retained modules, $E=B$", "Assigned pairs, $C$"]
    totals = ["28 / 36 = 0.778", "8 / 16 = 0.500", "2 / 4 = 0.500"]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.27, wspace=0.34)
    for j, ax in enumerate(axs):
        keep = np.ones((6, 6), bool)
        if j:
            keep[4:, :] = False
            keep[:, :2] = False
        if j == 2:
            keep = np.eye(6, k=2, dtype=bool)
        for r, c in np.ndindex(6, 6):
            win = pos[r] > neg[c]
            face = (BLUE if win else ROSE) if keep[r, c] else PALE
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc=face, ec="white", lw=1.4))
            if keep[r, c]:
                ax.text(c, r, "1" if win else "0", ha="center", va="center",
                        fontsize=7.5, color="white" if win else INK)
        if j < 2:
            ax.add_patch(Rectangle((1.5, -.5), 4, 4, ec=RED, lw=1.3, fill=False,
                                   clip_on=False, zorder=5))
        ax.set(xticks=range(6), yticks=range(6), xlim=(-.5, 5.5), ylim=(5.5, -.5))
        ax.set_xticklabels(neg)
        ax.set_yticklabels(pos)
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal")
        tag(ax, "abc"[j], titles[j], y=1.03)
        ax.set_xlabel("Non-defective module size", labelpad=3)
        ax.text(.5, -.27, totals[j], transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, fontweight="bold")
    axs[0].set_ylabel("Defective module size")
    save(fig, "example")


# ---------------------------------------------------------------- Figure: overview
def fig_funnel():
    """Teaser: modules and the score of one fixed rule (Random LR) at the four stages."""
    rows = [("A", "Full release, $A$", 18720, 111242, .7342),
            ("E", "Eligible, $E$", 17332, 103499, .6654),
            ("B", "Retained, $B$", 15428, 15428, .5138),
            ("C", "Assigned pairs, $C$", 15428, 15428, .5376)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.9), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.315, right=.985, top=.86, bottom=.215, wspace=.1)
    for i, (k, lab, p, n, c) in enumerate(rows):
        a.barh(i, p, height=.62, color=STAGE[k], lw=0)
        a.barh(i, n, left=p, height=.62, color=tint(STAGE[k], .62), lw=0)
        a.barh(i, p + n, height=.62, fc="none", ec=STAGE[k] if k != "B" else MID, lw=.5)
        total = p + n
        if total > 80000:
            a.text(total - 3000, i, f"{total:,}", ha="right", va="center", fontsize=8)
        else:
            a.text(total + 3000, i, f"{total:,}" if k == "B" else "same modules, paired",
                   ha="left", va="center", fontsize=8)
    a.set_yticks(range(4))
    a.set_yticklabels([r[1] for r in rows], fontsize=8)
    a.set(xlim=(0, 135000), ylim=(3.6, -.6), xlabel="Modules")
    a.set_xticks([0, 50000, 100000])
    a.set_xticklabels(["0", "50k", "100k"])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    b.axvline(.5, color=INK, lw=.6, ls=(0, (3, 2)))
    for i, (k, lab, p, n, c) in enumerate(rows):
        b.barh(i, c - .5, left=.5, height=.62, color=STAGE[k], lw=0)
        b.text(c + .012, i, f"{c:.3f}", ha="left", va="center", fontsize=8,
               color=RED if k == "C" else INK, fontweight="bold" if k == "C" else "normal")
    b.set(xlim=(.47, .86), ylim=(3.6, -.6), xlabel="Concordance", yticks=[])
    b.set_xticks([.5, .6, .7])
    b.spines["left"].set_visible(False)
    a.text(0, 1.04, "a", transform=a.transAxes, fontsize=11, fontweight="bold", va="bottom")
    b.text(0, 1.04, "b", transform=b.transAxes, fontsize=11, fontweight="bold", va="bottom")
    save(fig, "funnel")


# ---------------------------------------------------------------- Figure 2
def fig_stages(cells):
    resid = pd.read_csv(EV / "resid41_releases.csv", float_precision="round_trip")
    rules = [("ManualDown_Size", "Size"), ("TargetOnly_MeanRank", "Target mean rank"),
             ("HDP_Random_LR", "Random LR"), ("HDP_Random_LR_RankOLS", "Random LR, size removed")]
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.45), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.85, bottom=0.18, wspace=0.07)
    for j, (ax, (key, label)) in enumerate(zip(axs, rules)):
        src = resid[resid.rule == key] if key.endswith("RankOLS") else cells[cells.method == key]
        par = src.groupby("parent")[list("AEBC")].mean()
        assert len(par) == 39
        ax.axhline(.5, color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
        for i, st in enumerate("AEBC"):
            v = par[st].to_numpy()
            # Filled boxes keep the light end of the ramp legible; dots stay neutral.
            ax.boxplot(v, positions=[i], widths=.56, showfliers=False, zorder=2, patch_artist=True,
                       boxprops=dict(fc=tint(STAGE[st], .3), ec=INK, lw=.6),
                       whiskerprops=dict(color=INK, lw=.6),
                       capprops=dict(color=INK, lw=.6),
                       medianprops=dict(color=INK, lw=1.0))
            ax.scatter(i + rng.uniform(-.19, .19, len(v)), v, s=5, color=INK,
                       alpha=.32, lw=0, zorder=3)
        means = par.mean().to_numpy()
        ax.plot(range(4), means, color=INK, lw=1.0, marker="D", ms=3.8, mfc="white",
                mec=INK, mew=.9, zorder=5)
        for i, m in enumerate(means):
            ax.text(i, 1.035, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["$A$", "$E$", "$B$", "$C$"])
        ax.set_xlabel("Evaluation stage", labelpad=2)
        ax.set(xlim=(-.55, 3.55), ylim=(-.03, 1.1), yticks=np.arange(0, 1.01, .25))
        ax.spines["left"].set_bounds(0, 1)
        if j:
            ax.tick_params(left=False)
            ax.spines["left"].set_visible(False)
        tag(ax, "abcd"[j], label, x=-.02, y=1.1)
        print("stages", label, np.round(means, 4))
    axs[0].set_ylabel("Concordance")
    save(fig, "stages")


# ---------------------------------------------------------------- Figure 3
def fig_rules(est):
    s = est.copy()
    s["name"] = s.method.map(NAMES)
    assert s.name.notna().all()
    s = s.sort_values("selection", ascending=False).reset_index(drop=True)
    loss = -100 * s.selection
    assert round(spearmanr(s.rho, loss).statistic, 3) == .937
    assert (s.selection.abs() > s.assignment.abs()).all()

    fig = plt.figure(figsize=(7.1, 4.85))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1], left=.165, right=.985,
                          top=.93, bottom=.085, wspace=.3, hspace=.42)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1])

    y = np.arange(len(s))
    a.axvline(.5, color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
    a.hlines(y, s[["A", "B"]].min(axis=1), s[["A", "B"]].max(axis=1), color="#C4C4C4",
             lw=1.2, zorder=2)
    a.scatter(s.A, y, s=22, color=STAGE["A"], lw=0, zorder=3)
    # C is drawn as an open diamond so that a coincident B dot stays visible inside it.
    a.scatter(s.B, y, s=15, fc=STAGE["B"], ec=BLUE, lw=.5, zorder=4)
    a.scatter(s.C, y, s=34, marker="D", fc="none", ec=STAGE["C"], lw=1.1, zorder=5)
    a.set_yticks(y)
    a.set_yticklabels(s.name)
    a.set(ylim=(-.8, len(s) - .3), xlim=(.385, .76), xlabel="Concordance")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    for k in range(0, len(s), 2):
        a.axhspan(k - .5, k + .5, color="#F7F7F7", zorder=0, lw=0)
    n_gain = int((s.selection > 0).sum())
    a.axhline(n_gain - .5, color=INK, lw=.5)
    a.text(.757, n_gain - .62, "selection raises the score", ha="right", va="top",
           fontsize=7, style="italic")
    a.text(.757, n_gain - .38, "selection lowers the score", ha="right", va="bottom",
           fontsize=7, style="italic")
    a.legend(handles=[
        Line2D([], [], marker="o", ls="", color=STAGE["A"], ms=4.6, label="Full release, $A$"),
        Line2D([], [], marker="o", ls="", mfc=STAGE["B"], mec=BLUE, mew=.5, ms=4.2,
               label="Retained, $B$"),
        Line2D([], [], marker="D", ls="", mfc="none", mec=STAGE["C"], mew=1.1, ms=5,
               label="Assigned, $C$"),
    ], loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=3, columnspacing=1.0,
        handletextpad=.2)
    a.text(-.3, 1.025, "a", transform=a.transAxes, fontsize=10, fontweight="bold")

    col = np.where(s.selection < 0, BLUE, RED)
    b.axhline(0, color=INK, lw=.6)
    b.axvline(0, color=INK, lw=.6, ls=(0, (3, 2)))
    b.scatter(s.rho, loss, s=20, c=col, alpha=.85, ec="white", lw=.5, zorder=3)
    b.set(xlabel="Median score\u2013size correlation", ylabel="Selection loss, $A-B$ (pp)",
          xlim=(-.7, 1.08), ylim=(-9, 27))
    b.text(.03, .95, "Spearman\n$\\rho$ = 0.937", transform=b.transAxes, fontsize=7.5,
           va="top", linespacing=1.25)
    for key, dx, dy, ha in [("ENTL", .05, -.3, "left"), ("JIFA", 0, -2.5, "center"),
                            ("FedCPDP proxy", -.12, 2.4, "left"),
                            ("CTKCCA Fixed", .06, -1.0, "left")]:
        r = s[s.name == key].iloc[0]
        b.text(r.rho + dx, -100 * r.selection + dy, key, fontsize=6.5, ha=ha, va="center")
    tag(b, "b", y=1.03)

    xs, ys = 100 * s.selection.abs(), 100 * s.assignment.abs()
    lim = (.008, 40)
    c.plot(lim, lim, color=INK, lw=.6, ls=(0, (3, 2)))
    c.fill_between(lim, lim, [lim[1]] * 2, color=PALE, lw=0, zorder=0)
    c.scatter(xs, ys, s=20, c=col, alpha=.8, ec="white", lw=.5, zorder=3)
    c.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
          xlabel="Selection change, $|B-A|$ (pp)", ylabel="Assignment change, $|C-B|$ (pp)")
    c.set_xticks([.01, .1, 1, 10])
    c.set_yticks([.01, .1, 1, 10])
    c.set_xticklabels(["0.01", "0.1", "1", "10"])
    c.set_yticklabels(["0.01", "0.1", "1", "10"])
    c.minorticks_off()
    c.text(.05, .93, "assignment larger", transform=c.transAxes, fontsize=7, va="top",
           style="italic")
    c.text(.22, .04, "selection larger (28 of 28)", transform=c.transAxes, fontsize=7,
           ha="left", style="italic")
    r = s[s.name == "SizeResidual TCA"].iloc[0]
    c.annotate("SizeResidual TCA", (100 * abs(r.selection), 100 * abs(r.assignment)),
               xytext=(-4, 9), textcoords="offset points", fontsize=6.5, ha="center")
    b.legend(handles=[
        Line2D([], [], marker="o", ls="", color=BLUE, ms=4.5, label="Selection lowers score (23)"),
        Line2D([], [], marker="o", ls="", color=RED, ms=4.5, label="Selection raises score (5)"),
    ], loc="lower right", bbox_to_anchor=(1.02, .0), ncol=1, handletextpad=.1,
        borderaxespad=0, fontsize=7)
    tag(c, "c", y=1.03)
    save(fig, "rules")


# ---------------------------------------------------------------- Figure 4
def fig_modern(res):
    groups = [
        ("Replaces history", [("linear_base", "UniXcoder linear head"), ("judge", "Flash"),
                              ("astra", "Astra"), ("claude", "Opus")]),
        ("Fused with history (batch ranks)", [("fusion", "Flash"), ("astra_batch", "Astra"),
                                              ("claude_batch", "Opus")]),
        ("Breaks history ties only", [("judge_break", "Flash"), ("astra_break", "Astra"),
                                      ("claude_break", "Opus")]),
    ]
    colours = [BLUE, MID, RED]
    panels = [("all", "All 240 pairs"), ("agreed", "126 changes both reviewers rated clear fixes")]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    fig.subplots_adjust(left=.2, right=.99, top=.9, bottom=.15, wspace=.07)
    for j, (ax, (sample, title)) in enumerate(zip(axs, panels)):
        d = res[res["sample"] == sample].set_index("model")
        ax.axvline(0, color=INK, lw=.6, ls=(0, (3, 2)), zorder=1)
        y, ticks, labels = 0, [], []
        for (head, rows), colour in zip(groups, colours):
            if not j:
                ax.text(-.5, y - .1, head, transform=ax.get_yaxis_transform(), fontsize=7.5,
                        fontweight="bold", va="center", ha="left")
            y += 1
            for key, label in rows:
                r = d.loc[key]
                ax.hlines(y, r.lo_pp, r.hi_pp, color=colour, lw=1.2, zorder=2)
                ax.scatter(r.delta_pp, y, marker="s", s=20, color=colour, zorder=3)
                ax.text(27.5, y, f"{r.delta_pp:+.2f}".replace("-", "\u2212"), fontsize=7.5,
                        va="center", ha="right")
                ticks.append(y)
                labels.append(label)
                y += 1
            y += .45
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set(xlim=(-19, 28), ylim=(y - .8, -.6), xticks=[-15, -10, -5, 0, 5, 10, 15])
        ax.set_xlabel("Difference from 12-month history (pp)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(-15, 15)
        ax.text(-19, -1.25, "ab"[j], fontsize=10, fontweight="bold", va="center")
        ax.text(-15.5, -1.25, title, fontsize=8.5, va="center")
    save(fig, "modern")
    return res[(res["sample"].isin(["all", "agreed"]))]


# ---------------------------------------------------------------- Figure: identity
def fig_identity():
    d = pd.read_csv(EV / "differences75.csv")
    panels = [("decomposition", "Partners permuted among retained modules"),
              ("redraw", "Equal-size modules redrawn")]
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.35), sharex=True)
    fig.subplots_adjust(left=.15, right=.97, top=.92, bottom=.14, hspace=.42)
    bins = np.arange(-.9, .95, .05)
    for j, (ax, (key, title)) in enumerate(zip(axs, panels)):
        g = d[d.experiment == key].gap_pp.to_numpy()
        assert len(g) == 1000
        ax.hist(g[g > 0], bins=bins, color=BLUE, lw=0)
        ax.hist(g[g < 0], bins=bins, color=RED, lw=0)
        ax.axvline(0, color=INK, lw=.6, ls=(0, (3, 2)))
        lead, trail = int((g > 0).sum()), int((g < 0).sum())
        ax.text(.98, .92, f"Random LR leads\nin {lead:,} draws", transform=ax.transAxes,
                ha="right", va="top", color=BLUE, fontsize=8.5, linespacing=1.15)
        if trail:
            ax.text(.02, .92, f"Target mean rank\nleads in {trail}", transform=ax.transAxes,
                    ha="left", va="top", color=RED, fontsize=8.5, linespacing=1.15)
        ax.set_ylabel("Draws")
        tag(ax, "ab"[j], title, x=-.17, y=1.03)
        print("identity", key, lead, trail, np.round(np.quantile(g, [.025, .975]), 2))
    axs[1].set_xlabel("Random LR minus target mean rank (pp)")
    axs[1].set_xlim(-.9, .9)
    save(fig, "identity")


# ---------------------------------------------------------------- Figure: matched scores
def fig_matched(est):
    f = pd.read_csv(EV / "forest_data.csv")
    f = f[f.reference == "TargetOnly_MeanRank"].set_index("method")
    s = est.set_index("method").sort_values("C")
    y = np.arange(len(s))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 4.25), sharey=True,
                               gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=.175, right=.985, top=.94, bottom=.105, wspace=.06)
    for k in range(0, len(s), 2):
        for ax in (a, b):
            ax.axhspan(k - .5, k + .5, color="#F7F7F7", zorder=0, lw=0)
    a.axvline(.5, color=INK, lw=.6, ls=(0, (3, 2)))
    a.hlines(y, s.C_lo, s.C_hi, color=BLUE, lw=1.1)
    a.scatter(s.C, y, marker="s", s=15, color=BLUE, zorder=3)
    a.set(xlabel="Matched concordance, $C$", xlim=(.38, .60), ylim=(-.7, len(s) - .3))
    a.set_yticks(y)
    a.set_yticklabels([NAMES[m] for m in s.index])
    b.axvline(0, color=INK, lw=.6, ls=(0, (3, 2)))
    for i, m in enumerate(s.index):
        if m == "TargetOnly_MeanRank":
            b.text(0.4, i, "reference", fontsize=8, style="italic", va="center")
            continue
        r = f.loc[m]
        col = RED if r.Holm < .05 else BLUE
        b.hlines(i, r.pooled_lo, r.pooled_hi, color=col, lw=1.1)
        b.scatter(r.gap, i, marker="s", s=15, color=col, zorder=3)
        if r.Holm < .05:
            b.text(r.pooled_hi + .5, i, f"adjusted $p$ = {r.Holm:.3f}", color=RED, fontsize=8,
                   va="center")
    b.set(xlabel="Difference from target mean rank (pp)", xlim=(-16, 9))
    for ax in (a, b):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    a.text(0, 1.012, "a", transform=a.transAxes, fontsize=11, fontweight="bold")
    b.text(0, 1.012, "b", transform=b.transAxes, fontsize=11, fontweight="bold")
    print("matched: gaps", round(f.gap.min(), 2), round(f.gap.max(), 2),
          "Holm<.05:", list(f[f.Holm < .05].name), "C_lo>.5:", int((s.C_lo > .5).sum()))
    save(fig, "matched")


# ---------------------------------------------------------------- Figure: length correction
def fig_probe():
    d = pd.read_csv(EV / "signed75.csv")
    names = {"codet5p_110m_emb": "CodeT5+", "jina_code_v2": "Jina",
             "qwen25_coder_1_5b": "Qwen 1.5B", "qwen25_coder_3b": "Qwen 3B",
             "starcoder2_3b": "StarCoder2"}
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    fig.subplots_adjust(left=.22, right=.97, top=.86, bottom=.17)
    ax.axvline(0, color=INK, lw=.6, ls=(0, (3, 2)))
    for i, key in enumerate(names):
        for head, off, mk in [("linear", -.17, "o"), ("mlp", .17, "s")]:
            r = d[(d.encoder == key) & (d["head"] == head)].iloc[0]
            ax.annotate("", xy=(r.rp, i + off), xytext=(r.base, i + off),
                        arrowprops=dict(arrowstyle="-|>", color="#9E9E9E", lw=1,
                                        shrinkA=3, shrinkB=3, mutation_scale=7))
            ax.scatter(r.base, i + off, marker=mk, s=22, fc="white", ec=BLUE, lw=1.1, zorder=3)
            ax.scatter(r.rp, i + off, marker=mk, s=22, color=RED, lw=0, zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names.values())
    ax.set(ylim=(len(names) - .45, -.55), xlim=(-.56, .46),
           xlabel="Correlation of score with log size")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.1, ms=5, label="Base"),
        Line2D([], [], marker="o", ls="", color=RED, ms=5, label="Length-corrected"),
        Line2D([], [], marker="o", ls="", color="#9E9E9E", ms=4.5, label="linear"),
        Line2D([], [], marker="s", ls="", color="#9E9E9E", ms=4.5, label="MLP"),
    ], loc="lower center", bbox_to_anchor=(.4, 1.0), ncol=4, columnspacing=.8,
        handletextpad=.1, fontsize=8)
    print("probe: flips", int(((d.base > 0) & (d.rp < 0)).sum()), "of", len(d))
    save(fig, "probe")


# ---------------------------------------------------------------- Figure: fusion
def fig_fusion():
    # Credits from the fusion outcome table of v84 (66 history losses, 39 ties, 135 wins).
    moves = {"Flash": (26.0, 6.5, -34.5), "Astra": (30.0, 8.5, -27.0), "Opus": (24.0, 7.0, -25.5)}
    g = pd.read_csv(EV / "commit_gap.csv", encoding="utf-8")
    # Judges are unordered categories, so they get greys and marker shapes, not hues.
    judge_style = {"Flash": (SILVER, "o"), "Astra": (INK, "s"), "Opus": (GREY, "^")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.075, right=.99, top=.86, bottom=.2, wspace=.24)
    a.axvline(0, color=INK, lw=.6)
    for i, (judge, (rec, tie, over)) in enumerate(moves.items()):
        a.barh(i, rec, height=.52, color=BLUE, lw=0)
        a.barh(i, tie, left=rec, height=.52, color=LIGHT, lw=0)
        a.barh(i, over, height=.52, color=RED, lw=0)
        a.text(rec / 2, i, f"{rec:g}", ha="center", va="center", color="white", fontsize=8.5)
        a.text(rec + tie / 2, i, f"{tie:g}", ha="center", va="center", color=INK, fontsize=8.5)
        a.text(over / 2, i, f"{-over:g}", ha="center", va="center", color="white", fontsize=8.5)
        net = rec + tie + over
        a.text(rec + tie + 1.5, i, f"net {net:+g}".replace("-", "\u2212"), ha="left",
               va="center", fontsize=8.5, fontweight="bold")
        assert net == {"Flash": -2.0, "Astra": 11.5, "Opus": 5.5}[judge]
    a.set_yticks(range(3))
    a.set_yticklabels(moves.keys())
    a.set(xlim=(-38, 52), ylim=(2.6, -.6), xlabel="Pair credits relative to history alone")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=BLUE),
                      plt.Rectangle((0, 0), 1, 1, color=LIGHT)],
             labels=["History wins overturned", "History losses recovered", "Gain on ties"],
             loc="lower center", bbox_to_anchor=(.5, .98), ncol=3, columnspacing=.9,
             handlelength=1, handletextpad=.4, fontsize=8)
    a.text(-.08, 1.13, "a", transform=a.transAxes, fontsize=11, fontweight="bold")

    gaps = list(dict.fromkeys(g.gap))
    assert len(gaps) == 4
    b.axhline(0, color=INK, lw=.6)
    b.axhspan(-8, 0, color=ROSE, alpha=.45, lw=0, zorder=0)
    for judge in moves:
        v = g[g.judge == judge].set_index("gap").loc[gaps, "net"].to_numpy()
        colour, marker = judge_style[judge]
        b.plot(range(4), v, color=colour, lw=1.2, marker=marker, ms=5, mfc="white", mec=colour,
               mew=1.2, label=judge, zorder=3, clip_on=False)
    pairs = g[g.judge == "Flash"].set_index("gap").loc[gaps, "pairs"].to_numpy()
    b.set_xticks(range(4))
    b.set_xticklabels([f"{lab}\n({n} pairs)" for lab, n in zip(["0 (tie)", "1", "2\u20133", "4+"], pairs)])
    b.set(xlabel="Difference in 12-month commit counts", ylabel="Net credits from fusion",
          xlim=(-.3, 3.3), ylim=(-8, 10))
    b.text(-.24, -7.6, "fusion loses credits", ha="left", va="bottom", fontsize=7.5,
           style="italic", color=GREY)
    b.legend(loc="upper right", ncol=3, columnspacing=.9, handlelength=1, handletextpad=.4,
             bbox_to_anchor=(1.0, 1.16), fontsize=8)
    b.text(-.17, 1.13, "b", transform=b.transAxes, fontsize=11, fontweight="bold")
    print(g[["gap", "judge", "pairs", "net"]].to_string(index=False))
    save(fig, "fusion")


# ---------------------------------------------------------------- Figure: critical difference
def fig_cd():
    ranks = pd.read_csv(EV / "parent_ranks.csv").set_index("parent")
    pairs = pd.read_csv(EV / "cd_pairs.csv")
    cd = float(pairs.CD.iloc[0])
    m = ranks.mean().sort_values()
    assert len(ranks) == 39 and len(m) == 28
    target_only = {"ManualDown_Size", "SingleMetric_Complexity", "TargetOnly_MeanRank", "CLAMI"}
    lo, hi = 10.5, 19.5
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(lo - 5.2, hi + 5.2), ylim=(-15.6, 3.4))
    ax.axis("off")
    ax.hlines(0, lo, hi, color=INK, lw=.8)
    for t in range(11, 20):
        ax.vlines(t, 0, .35, color=INK, lw=.8)
        ax.text(t, .55, str(t), ha="center", va="bottom", fontsize=8.5)
    ax.text((lo + hi) / 2, 1.55, "Mean rank over 39 projects (lower is better)", ha="center",
            va="bottom", fontsize=9)
    # Monochrome, as in the classic diagram; blue is reserved for the target-only rules.
    ax.hlines(2.95, lo + .3, lo + .3 + cd, color=INK, lw=1.0)
    ax.vlines([lo + .3, lo + .3 + cd], 2.78, 3.12, color=INK, lw=1.0)
    ax.text(lo + .3 + cd + .25, 2.95, f"critical difference = {cd:.2f}", va="center",
            fontsize=8.5)
    # Maximal groups of rules whose mean ranks lie within one critical difference.
    vals = m.to_numpy()
    groups, last = [], -1
    for i in range(len(vals)):
        j = int(np.searchsorted(vals, vals[i] + cd, side="right")) - 1
        if j > last and j > i:
            groups.append((vals[i], vals[j]))
            last = j
    for k, (a, b) in enumerate(groups):
        ax.hlines(-.75 - .55 * k, a - .06, b + .06, color="#3A3A3A", lw=2.0, zorder=4,
                  capstyle="butt")
    top = -.75 - .55 * len(groups) - .45
    half = len(m) // 2
    for i, (key, r) in enumerate(m.items()):
        left = i < half
        row = i if left else len(m) - 1 - i
        y = top - .92 * row
        xe = lo - .35 if left else hi + .35
        own = key in target_only
        col = BLUE if own else INK
        ax.plot([r, r, xe], [0, y, y], color=BLUE if own else "#B8B8B8", lw=.8 if own else .5,
                zorder=2 if own else 1)
        ax.scatter(r, 0, s=11 if own else 7, color=col, zorder=5, lw=0)
        ax.text(xe - .12 if left else xe + .12, y, f"{NAMES[key]}  {r:.2f}" if left else
                f"{r:.2f}  {NAMES[key]}", ha="right" if left else "left", va="center",
                fontsize=8.5, color=col, fontweight="bold" if own else "normal")
    print("cd", round(cd, 2), "range", round(vals[0], 2), round(vals[-1], 2), "groups", len(groups),
          "pairs beyond CD", int(pairs.exceeds_CD.sum()),
          list(zip(pairs[pairs.exceeds_CD].lower_rank, pairs[pairs.exceeds_CD].higher_rank)))
    save(fig, "cd")


if __name__ == "__main__":
    cells = pd.read_csv(EV / "expanded_cells.csv", float_precision="round_trip")
    est = pd.read_csv(EV / "expanded_estimates.csv", float_precision="round_trip")
    assert len(cells) == 2100 and len(est) == 28
    fig_example()
    fig_funnel()
    fig_stages(cells)
    fig_rules(est)
    fig_identity()
    fig_matched(est)
    fig_probe()
    fig_fusion()
    fig_cd()
    used = fig_modern(pd.read_csv(EV / "results82.csv"))
    keys = ["linear_base", "judge", "astra", "claude", "fusion", "astra_batch",
            "claude_batch", "judge_break", "astra_break", "claude_break", "hist"]
    print(used[used.model.isin(keys)][["sample", "model", "n", "credits", "accuracy",
                                       "delta_pp", "lo_pp", "hi_pp"]].round(2).to_string(index=False))
    print("figures written to", OUT)
