# Earlier related coursework

The KANFIS implementation is a **separate project**, not an extension of the experiments below. These repositories offer architectural context; their datasets, metrics and experimental protocols are not directly comparable.

## ADAR–ANFIS (Computational Intelligence, 2026)

- Repository: https://github.com/mhe931/Computational-Intelligence
- Core Python: [`adar_anfis.py`](https://github.com/mhe931/Computational-Intelligence/blob/main/adar_anfis.py)
- The earlier project implemented an adaptive fuzzy inference framework with Gaussian membership functions, learnable weights for attributes and rules, and dynamic rule growth. Its synthetic 27-feature regression benchmark compares a static ANFIS baseline with ADAR–ANFIS.
- The saved earlier project results report RMSE **15.0234** (baseline) and **14.6540** (ADAR), with **5** and **9** rules respectively. These are **regression** measurements on synthetic data, not KANFIS classification scores.
- Difference: ADAR–ANFIS explicitly manages fuzzy rule structure; the present one-layer KANFIS uses additive learned fuzzy edge functions and soft gates. Its gate threshold visualizations are not hard pruning.

## Fuzzy transformer-health example (AI PowerSystem)

- Repository: https://github.com/mhe931/AI_PowerSystem
- Example: [`midterm_report.html`](https://github.com/mhe931/AI_PowerSystem/blob/main/midterm_report.html)
- Applies a classical Mamdani fuzzy-inference example to transformer loading, oil temperature and ambient temperature; its linguistic rules help explain uncertainty in engineering thresholds.
- It is an **illustrative fuzzy inference application**, not KANFIS, and it does not supply a numerical baseline for the Wisconsin Diagnostic dataset.

For academic attribution and methodological limitations, use the primary technical report, not this contextual overview alone.
