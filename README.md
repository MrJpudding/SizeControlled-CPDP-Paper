# Size Matching Changes Who Is Scored: replication package

Code and data for the paper *Size Matching Changes Who Is Scored: Separating Sample Selection from Pair Assignment in Defect Prediction Benchmarks*.

The paper holds the predictions of 28 scoring rules fixed on 75 releases from 39 projects and measures concordance on four nested comparison sets: the full release, modules with an eligible partner, the retained modules, and the assigned pairs. A second study repeats the design on 240 size-matched file pairs from 24 Java and Python repositories. This repository contains the frozen scores, the matched pairs, the pair-level decisions, and the scripts that turn them into every reported number, table, and figure. The manuscript itself is not distributed here.

## Layout

| Path | Contents |
|---|---|
| `evidence/` | Analysis scripts, frozen module scores, matched pair tables, pair-level decisions of every scorer, aggregate review counts, and the CSV ledgers behind each result |
| `generated/` | Reference outputs of the analysis scripts: 51 tables (`.tex`) and 14 plots (`.pdf`). `verify.py` rebuilds them and compares |
| `make_figures.py` | Draws the ten figures of the paper from `evidence/` into `figures/` |
| `make_tables.py` | Typesets the appendix table of all 28 rules from `evidence/` into `tables/` |
| `prompts.txt` | Prompt templates used for the language-model judges |
| `verify.py` | Offline replay and consistency check |
| `SHA256.json` | Digest of every distributed file, checked by `verify.py` |
| `ARTIFACT_NOTES.txt` | File-by-file notes on the evidence package |

## Reproducing the results

```bash
python -X utf8 -B verify.py          # replay the analyses and compare with the stored outputs
python -X utf8 -B make_figures.py    # figures of the paper
python -X utf8 -B make_tables.py     # appendix table of the paper
```

`verify.py` runs offline. It checks `SHA256.json`, confirms that tampering is detected, and regenerates the 51 tables, the 14 plots, and the derived CSV ledgers in a temporary copy, which it compares with the stored files. The working directory is never modified.

Tested environment: Python 3.11.3, numpy 1.26.4, scipy 1.15.2, pandas 2.2.2, matplotlib 3.8.4, scikit-learn 1.5.0, PyMuPDF 1.27.2.3 on Windows. The plots use Times New Roman, which is not distributed here; the exact raster comparison in `verify.py` assumes that font is installed.

`evidence/layout80.py` and `evidence/figures75.py` rewrite files in `generated/` in place. Run them only in a scratch copy.

## What is and is not included

Included: module-level scores for all 28 scoring rules on all 75 releases, the 15,428 matched pair indices, pair-level decisions for every history, code, and judge configuration on the 240 file pairs, prompt templates, aggregate repository-by-category counts from the human review, and every script that turns these inputs into the reported results.

Not included:

- the original PROMISE, AEEEM, NASA, ReLink, and SoftLab tables and the source repositories of the file-pair cohorts, which must be obtained from their original distributors;
- embedding caches, model weights, and raw responses of the language-model judges;
- author emails and the commit and path mappings for the activity comparison;
- reviewer packets, individual completed rating forms, and randomization keys.

Refitting models from raw data therefore requires these external resources. `ARTIFACT_NOTES.txt` lists the optional rebuild scripts and the inputs each one expects.

## License

Source code is released under the MIT License. Data, tables, notes, and reference outputs are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0). See [`LICENSE`](LICENSE) for both and for what they do not cover.
