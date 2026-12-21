"""Typeset the two appendix tables on the 28 scoring rules (descriptions and four-stage scores).

Run from the repository root:  python -X utf8 -B make_tables.py
"""
from pathlib import Path

import re

import pandas as pd

from make_figures import EV, NAMES, ROOT

GROUPS = [
    ("Target only", ["ManualDown_Size", "SingleMetric_Complexity", "TargetOnly_MeanRank", "CLAMI"]),
    ("Transfer controls", ["HDP_Random_LR", "HDP_Random_SignFlip_LR", "HDP_Spearman",
                           "HDP_Construct", "HDP_PCA", "HDP_CORAL", "HDP_TCA",
                           "HDP_SizeResidual_TCA"]),
    ("Adapted transfer methods", ["HDP_KS_Nam", "HDP_FeSCH", "HDP_CCA_Plus", "HDP_CTKCCA_Fixed",
                                  "HDP_HDA_2018", "HDP_MVSE_2019", "HDP_KSETE_2021",
                                  "HDP_DTRMM_2023", "HDP_OT_EGW_2023", "HDP_ENTL_2023",
                                  "HDP_JIFA_2024", "HDP_MNAFM_2025", "HDP_PEAPOD_2025",
                                  "HDP_FD_HDP_2026"]),
    ("Single-source proxies", ["HDP_TSEL_2019", "HDP_FedCPDP_2026"]),
]


def pp(x):
    text = f"{100 * x:+.2f}"
    return "0.00" if text in ("+0.00", "-0.00") else text


def main():
    s = pd.read_csv(EV / "expanded_estimates.csv", float_precision="round_trip").set_index("method")
    assert sum(len(g) for _, g in GROUPS) == 28 == len(s)
    rows = []
    for head, keys in GROUPS:
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{head}}}}}\\")
        for k in keys:
            r = s.loc[k]
            rows.append(
                f"{NAMES[k]} & {r.rho:+.3f} & {r.A:.4f} & {r.E:.4f} & {r.B:.4f} & {r.C:.4f} & "
                f"{pp(r.selection)} [{pp(r.selection_lo)}, {pp(r.selection_hi)}] & "
                f"{pp(r.assignment)} [{pp(r.assignment_lo)}, {pp(r.assignment_hi)}]\\\\")
        rows.append(r"\addlinespace")
    rows.pop()
    body = "\n".join(rows).replace("-", "$-$").replace("OT$-$EGW", "OT-EGW").replace("FD$-$HDP", "FD-HDP")
    tex = (
        "\\begin{table*}[!t]\\centering\\footnotesize\n"
        "\\caption{Four-stage concordance for all 28 scoring rules, averaged over 39 projects. "
        "Selection is $B-A$ and assignment is $C-B$, in percentage points with 95\\% project "
        "bootstrap intervals. $\\rho$ is the median within-release Spearman correlation between "
        "score and size.}\\label{t:rules28}\n"
        "\\setlength{\\tabcolsep}{5pt}\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule\n"
        "Rule & $\\rho$ & $A$ & $E$ & $B$ & $C$ & Selection $B-A$ & Assignment $C-B$\\\\\\midrule\n"
        + body + "\n\\bottomrule\\end{tabular}\n\\end{table*}\n")
    out = ROOT / "tables"
    out.mkdir(exist_ok=True)
    (out / "rules28.tex").write_text(tex, encoding="utf-8")
    rule_descriptions(out)


OLD = ROOT


def rule_descriptions(out):
    """One line per rule, taken verbatim from the v84 implementation audit table."""
    src = (OLD / "generated" / "provenance60.tex").read_text(encoding="utf-8")
    body = src.split("\\midrule", 1)[1].split("\\bottomrule")[0]
    settings = {}
    cfg = (OLD / "generated" / "config68.tex").read_text(encoding="utf-8")
    for line in cfg.split("\\midrule", 1)[1].split("\\bottomrule")[0].splitlines():
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        if len(cells) == 2:
            for name in cells[0].split(","):
                settings[name.strip()] = cells[1]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        head = re.search(r"\\multicolumn\{4\}\{@\{\}l\}\{\\textit\{([^}]*)\}\}", line)
        if head:
            rows.append(rf"\addlinespace\multicolumn{{4}}{{@{{}}l}}{{\textit{{{head.group(1)}}}}}\\")
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        if len(cells) != 4:
            continue
        key = re.sub(r"~?\\cite\{[^}]*\}", "", cells[0]).strip()
        setting = settings.pop(key)
        name = cells[0].replace("KS Nam", "KS").replace("Target rank", "Target mean rank")
        rows.append(f"{name} & {cells[1]} & {cells[3]} & {setting}\\\\")
    assert sum("&" in r for r in rows) == 28 and not settings, (len(rows), settings)
    tex = (
        "\\begin{table*}[!t]\\centering\\footnotesize\n"
        "\\caption{The 28 scoring rules as implemented. Controls are rules we built, variants adapt "
        "the cited method to the shared framework, and proxies omit defining steps of the cited "
        "method. In the settings, $d_s,d_t$ are the source and target metric counts, $n_s,n_t$ "
        "the sample sizes, and $k$ the alignment width.}\\label{t:ruledesc}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llp{.39\\textwidth}p{.37\\textwidth}@{}}\\toprule\n"
        "Rule & Status & Scoring path & Settings\\\\\\midrule\n" + "\n".join(rows).replace("\\addlinespace", "", 1)
        + "\n\\bottomrule\\end{tabular}\n\\end{table*}\n")
    (out / "ruledesc.tex").write_text(tex, encoding="utf-8")
    print("tables written")


if __name__ == "__main__":
    main()
