# KANFIS — Computational Intelligence (ICAT3360)

**University of Vaasa · Daniel Ebrahimzadeh Esfahani · 2026**

A **paper-guided teaching implementation** of Type-1 and Interval Type-2 KANFIS, evaluated on the Breast Cancer Wisconsin Diagnostic dataset. This repository contains the executable Python code and Jupyter notebook, the research presentation, the ten-page technical report, figures, a reloadable checkpoint and reproducibility evidence.

> **Academic scope:** This is an exploratory, fixed-split study—not an independently confirmed numerical reproduction of Yong et al. (2026) or a medical diagnostic tool. The paper's and this repository's measured results have different configurations. Earlier development feedback informed local settings, as explained in the report.

## Start here

| Purpose | File |
| --- | --- |
| Study and run the implementation | [`KANFIS_BCW_Implementation.ipynb`](KANFIS_BCW_Implementation.ipynb) |
| Run the equivalent Python program | [`KANFIS_BCW_Implementation.py`](KANFIS_BCW_Implementation.py) |
| Technical report (PDF) | [`reports/KANFIS_Technical_Report.pdf`](reports/KANFIS_Technical_Report.pdf) |
| Editable report (Word) | [`reports/KANFIS_Technical_Report.docx`](reports/KANFIS_Technical_Report.docx) |
| 15-slide research presentation | [`presentations/KANFIS_Research_Presentation.pptx`](presentations/KANFIS_Research_Presentation.pptx) |
| Presentation PDF | [`presentations/KANFIS_Research_Presentation.pdf`](presentations/KANFIS_Research_Presentation.pdf) |
| Source paper | [`paper/yong26a.pdf`](paper/yong26a.pdf) |
| Review and disclosure | [`ACADEMIC_INTEGRITY_AND_SOURCE_AUDIT.md`](ACADEMIC_INTEGRITY_AND_SOURCE_AUDIT.md) |
| Connection to earlier projects | [`RELATED_PROJECTS.md`](RELATED_PROJECTS.md) |

A separate [Persian-language learning and presentation guide](https://docs.google.com/document/d/10a0I_dKBHHKgsdOM_aI5Fnvq2sG6tqBobE7IwA65Bw4/edit) is maintained in Google Docs.

## Quick start

Requires Python 3.12 with packages listed in `requirements.txt` (the reviewed environment used CPU PyTorch 2.10.0).

```bash
python -m pip install -r requirements.txt
python KANFIS_BCW_Implementation.py
```

To use the notebook, open `KANFIS_BCW_Implementation.ipynb` in Jupyter or Google Colab, install dependencies, and execute cells from top to bottom. The original notebook's code cells were executed sequentially in one Python process and its plots and stdout were captured. The interactive Jupyter/Colab interface was not separately verified.

**Important:** The script writes metrics, checkpoint and plots to the current directory and `figures/`; it can overwrite the committed reference outputs. Run in a separate working copy if you need to preserve the saved evidence.

## Dataset, models, and results

- Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn: **569 rows, 30 numerical features**.
- Stratified partitions: **364 training, 91 validation, 114 evaluation**; malignant is encoded as `1`.
- Local models: logistic regression, MLP, Type-1 KANFIS and Interval Type-2 KANFIS.
- All four models reached **98.25% accuracy** on the 114 evaluation rows. The difference in AUROC on this single split does not establish a model ranking.
- IT2-KANFIS identified **40/42 malignant** and **72/72 benign** evaluation records. The two false negatives matter when interpreting the outcome.
- In a paired ablation, adding all three penalties reduced mean gates at or above 0.5 from **29.17 to 6.17 per hidden unit** without changing observed accuracy. Lower-valued gates remain nonzero; the model does **not** implement hard feature pruning.

Results and configuration are stored in the repository root (`test_metrics.csv`, `test_predictions.csv`, `ablation.csv`, `run_manifest.json`, `experiment_config.json`, `split_indices.json`, `demo_prediction.json`, etc.). Plots are under `figures/`. A reloadable model is in `IT2_KANFIS_checkpoint.pt`.

## Source and disclosure

- Yong, B. et al. (2026). *KANFIS: A Neuro-Symbolic Framework for Interpretable and Uncertainty-Aware Learning*. ICML / PMLR 306. https://proceedings.mlr.press/v306/yong26a.html
- Breast Cancer Wisconsin (Diagnostic). https://doi.org/10.24432/C5DW2B
- scikit-learn dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

AI assistance supported the implementation, writing, figures and review; see the audit for detail. Repository publication is for coursework archiving and demonstration, not an assertion of clinical validity. Redistribution of the supplied paper should follow the publisher's licence.
