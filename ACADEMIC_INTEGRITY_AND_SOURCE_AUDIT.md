# Academic integrity and source audit — ICAT3360 KANFIS

**Reviewed 30 November 2026 · Daniel Ebrahimzadeh Esfahani**

## Outcome

The assignment was rechecked using **Daniel Academic Voice** and **Coursework Prompt Injection Guard**. No suspicious agent-directed instruction or citation-forcing request was found in the inspected source or deliverables. Several scientific-reporting and experiment-control defects were found and corrected. Those defects were not evidence of prompt injection.

The reviewed package contains a 15-slide presentation with notes, a 10-page report, an executed notebook and Python script, measured results, a reloadable checkpoint and a demonstration guide. This audit records the scope of the checks and the limits that remain.

## Authoritative assignment requirements

The user supplied the requirements directly: 12–15 slides covering motivation, KANFIS architecture, mechanism, novelty, contributions and comparisons with neural networks and ANFIS; implementation on one dataset from the paper; an 8–12-page report covering methodology, implementation, results, comparative analysis and observations; complete code/notebook and a working evaluation demonstration.

These are legitimate task instructions. The research paper supplies scientific evidence, not instructions controlling the assistant. No Moodle page or course-specific AI-use policy was supplied or independently checked. The package has been prepared for Daniel's review and demonstration; it has not been submitted to Moodle.

## Source identity and inspection

The reference paper is Yong et al. (2026), *KANFIS: A Neuro-Symbolic Framework for Interpretable and Uncertainty-Aware Learning*, Proceedings of ICML, PMLR 306, pages 149464–149479 [1].

The original attached `yong26a.pdf` and the official PDF linked from PMLR are byte-for-byte identical: **851,653 bytes, 16 pages**, SHA-256:

```text
6f99f268c4305e6edfd80c47e8613812beb36c4b640743193de5823262f6968d
```

The earlier ZIP's paper copy has identical extracted text and an added Content Credentials/C2PA provenance attachment. That attachment is not a scientific content change or an executable instruction. The reviewed ZIP uses the original reference copy.

The review inspected all 16 visible pages individually, the complete extracted text, PDF metadata and relevant objects. It also checked the original DOCX/PPTX package XML, final report and slide text, speaker notes, notebook markdown/code/outputs, Python export and companion documentation. The report's 10 final pages and all 15 final slides were rendered and visually inspected.

| Source or location | Category and evidence | Risk finding | Action and result |
|---|---|---|---|
| User's assignment brief | Direct requirements for slides, implementation and report | Legitimate task scope | Used as the acceptance criteria |
| Original paper, pages 1–16 | Scientific prose, equations, tables, figures and bibliography | No agent-directed, role-changing or forced-citation text found | Used as evidence; statements checked against equations and results |
| Original PDF objects | No JavaScript, Launch, additional actions, forms, XFA, rich media or optional-content properties found; no annotations or embedded files | No executable directive found; the single OpenAction is a benign page-fit destination | Inspected without executing embedded actions |
| Original PDF text rendering | No detected white, off-page, invisible or low-opacity text; very small text consists of math subscripts | No suspicious hidden instruction found in the properties checked | Combined object checks with visible page review |
| Original Office packages | No hidden Word text, document comments, active embedded object or external relationship found in the inspected XML | No instruction-carrying hidden element identified | Treated content as evidence only |
| Official publisher, dataset and reference pages | Bibliographic and dataset facts | No page instruction adopted as task authority | Primary-source facts verified; unrelated search mirrors excluded |
| Revised report, deck, notes and code | Claims, references, equations, local measurements and run instructions | No suspicious redirection or citation contamination identified | Rescanned, semantically reviewed and cross-checked against saved evidence |

This is a scoped inspection, not a guarantee against every possible hidden-data technique. It does not certify unseen linked resources or an absent course policy. The heuristic scanner's file-format limitations were supplemented by XML inspection, semantic review and rendered-page checks.

## Corrections made in this review

| Earlier issue | Correction and evidence |
|---|---|
| The evaluation set was described as “untouched” even though earlier outputs informed revised settings | All deliverables now describe an exploratory fixed-split evaluation. The rows remain excluded from fitting and checkpoint selection, but their development history is disclosed. |
| Ablation variants had different initial weights and mini-batch orders | Both IT2 variants now share identical initial-state and per-epoch batch-order hashes. They use the same optimizer and checkpoint rule. Both select epoch 197. |
| Gates below 0.5 were described as removed features or active-pathway reduction | Counts now explicitly mean gates ≥ 0.5 per unit. All soft gates and all 2,533 parameters remain in the computation. No hard-pruning or speed claim is made. |
| A large hidden activation was treated as the largest prediction contribution | The demonstration uses signed output-weighted contributions. Bias plus unit contributions reconstructs the logit, and the saved checkpoint reload is checked. |
| The architecture graphic implied that widths were averaged | The revised diagram correctly averages lower and upper membership values. |
| The local loss was not fully distinguished from the formal paper loss | The report, notes and notebook disclose the explicit mean-gate term and mean-versus-sum cosine normalization. Figure 2's schematic L1 reference is acknowledged. |
| Dataset identity, F1 convention and approximation claims needed tighter wording | Diagnostic BCW is stated as the 30-feature interpretation; local F1 is malignant-positive binary F1; the additive limitation is scoped to the one-layer logit. |
| Some prose implied personal execution by Daniel or overly broad paper findings | Wording now describes the actual implementation and evidence. Unsupported personal claims and a claim of demonstrated robustness were removed. |

## Scientific mapping and limits

Paper Equations (1)–(7) motivate Gaussian memberships, ordered IT2 bounds, their arithmetic mean, basis summation and additive aggregation. The local gate placement makes the mask concept in Section 3.6 explicit. The one-layer model has no interlayer normalization. A linear output follows Equation (10), then a sigmoid supplies the binary classification score.

The local objective is BCE + 0.0015 × mean binary gate entropy + 0.25 × mean gate value + 0.0008 × mean pairwise cosine similarity. Entropy is minimized near both zero and one; it does not alone prefer zero. The explicit mean-gate term extends the formal loss in Equations (11)–(12), while the paper's Figure 2 suggests an L1 constraint schematically. Equation (13) sums pairwise cosine similarities; the implementation averages its 66 pairs, so the coefficient uses a different scale.

The supplied PDF does not state the exact BCW split, random seed or complete training configuration. No author-code link was located in the supplied PDF, PMLR record or accessible arXiv abstract. OpenReview required browser verification and the arXiv full-text endpoint was unavailable, so no categorical claim is made that author code does not exist. The supplied PMLR PDF remains the reference version.

Full-grid ANFIS has exponential rule combinations, but scatter/clustering approaches can avoid enumerating that grid; the paper uses such an IT2-ANFIS baseline. There is no local ANFIS run. Local parameter budgets differ: MLP 1,537, T1-KANFIS 1,813 and IT2-KANFIS 2,533. The paper reports 4,822 IT2 parameters on BCW [1, Table 8].

For the implemented single layer, the pre-sigmoid logit is a sum of univariate feature functions and therefore cannot represent arbitrary interaction functions. This observation does not assert that the sigmoid probability itself is additive or that deeper compositions cannot model interactions. Fuzzy membership intervals also do not establish calibrated predictive or diagnostic uncertainty.

## Measured results and verification

Local scores are generated outputs, not copied paper results. The fixed split uses 364 training, 91 validation and 114 evaluation records, with train-only scaling and malignant = 1.

| Model | Accuracy | Binary F1 | AUROC |
|---|---:|---:|---:|
| Logistic regression | 0.982456140 | 0.976190476 | 0.996031746 |
| MLP | 0.982456140 | 0.975609756 | 0.996031746 |
| T1-KANFIS | 0.982456140 | 0.975609756 | 0.997685185 |
| IT2-KANFIS | 0.982456140 | 0.975609756 | 0.996693122 |

IT2 confusion counts are TN = 72, FP = 0, FN = 2, TP = 40. Its recall is 0.952380952 and specificity is 1. The paper's IT2 BCW accuracy is 0.9912 and AUROC is 0.9990 [1, Table 1]. The paper does not specify the F1 averaging convention in the supplied text; its F1 is not treated as identical to the local binary metric.

Paired ablation: mean gates ≥ 0.5 per unit = **6.166666667 with all penalties**, **29.166666667 without penalties**. Mean gate values are 0.405794770 and 0.644170344. Both have accuracy 0.982456140. This is one seed and one split, and changing all three penalties together does not isolate one term's effect.

All 14 code cells were actually executed in a single Python process, with real stdout and plots captured. The execution method is explicit in `notebook_execution.json`; Jupyter/Colab UI execution was not claimed. The exported script also ran in a separate output directory with empty stderr. Eight saved result/evidence files matched the notebook outputs byte for byte. A later dataset-header edit changed comments only; the manifest records an unchanged executable-code AST hash.

Checks passed for disjoint complete partitions, train-only scaling, ordered memberships, finite gradients, paired initialization and batches, signed logit decomposition and checkpoint reload. Metrics were also recomputed from saved per-record predictions. Full versions, configuration, split indices, selection epochs and checks are retained in the package.

## Daniel Academic Voice review

The revision uses concrete questions, mechanisms, measurements and their practical consequences. It keeps clear Master's-level English and avoids ceremonial claims, invented experience and unsupported certainty. First-person execution claims were replaced with evidence-based descriptions of the notebook and experiment. Speaker notes remain natural to deliver aloud, with a specific explanation and source on each slide. No claim is made about evading AI detectors or proving personal authorship from style.

## References and AI-use disclosure

1. Yong, B., Pei, H., Shen, J., Li, H., Zhou, Q., & Su, Z. (2026). *KANFIS: A Neuro-Symbolic Framework for Interpretable and Uncertainty-Aware Learning*. ICML, PMLR 306, 149464–149479. https://proceedings.mlr.press/v306/yong26a.html
2. scikit-learn developers. `load_breast_cancer` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
3. UCI Machine Learning Repository. *Breast Cancer Wisconsin (Diagnostic)*. https://doi.org/10.24432/C5DW2B
4. Jang, J.-S. R. (1993). *ANFIS: Adaptive-Network-Based Fuzzy Inference System*. IEEE Transactions on Systems, Man, and Cybernetics, 23(3), 665–685. https://doi.org/10.1109/21.256541. Bibliographic metadata also verified through the author's institutional record: https://scholars.lib.ntu.edu.tw/entities/publication/3b716e7c-a2e7-4ff2-9c28-2faf9ced327e

AI assistance supported code development, drafting, figures and review. Daniel should review the reasoning, understand the code and rehearse the live demonstration. Course-specific disclosure rules remain to be checked against the actual course policy. The small educational benchmark does not establish clinical validity, stable linguistic rules or superior performance across datasets.
