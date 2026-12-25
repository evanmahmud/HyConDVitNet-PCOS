<div align="center">

<h1>HyConDViT-Net</h1>

<h3>Calibrated hybrid neural logit fusion for polycystic ovarian morphology classification in ultrasonography</h3>

<p>
  <strong>Official Implementation &amp; Reproducibility Repository</strong><br>
  <em>Discover Artificial Intelligence</em> (Major Revision, 2026)
</p>

<p>
  <code>Python 3.14</code> &nbsp;|&nbsp;
  <code>PyTorch 2.15 + CUDA 13</code> &nbsp;|&nbsp;
  <code>timm 1.0.32</code> &nbsp;|&nbsp;
  <code>9 Backbones (3 Families)</code> &nbsp;|&nbsp;
  <code>15 Multi-Seed Runs</code> &nbsp;|&nbsp;
  <code>3 External Cohorts</code> &nbsp;|&nbsp;
  <code>50-Case Blinded Clinical Review</code>
</p>

<p>
  <a href="#key-highlights">Highlights</a> &middot;
  <a href="#architecture-and-calibrated-fusion">Architecture</a> &middot;
  <a href="#dataset-integrity-audit">Data Audit</a> &middot;
  <a href="#experimental-results">Results</a> &middot;
  <a href="#triple-external-validation">External Validation</a> &middot;
  <a href="#blinded-radiological-review">Clinician Review</a> &middot;
  <a href="#knowledge-distillation-and-inference-latency">Distillation</a> &middot;
  <a href="#repository-structure">Repository</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

> [!IMPORTANT]
> **Clinical Scope (PCOM vs. PCOS):** Ultrasound imaging alone assesses **polycystic ovarian morphology (PCOM)**, which is one component of the Rotterdam criteria. It is not a standalone clinical diagnosis of polycystic ovary syndrome (PCOS), which also requires hyperandrogenism and/or ovulatory dysfunction. All framing, evaluations, and deployment caveats in this repository reflect PCOM classification.

---

## Key Highlights

- **Leakage-Free Data Integrity Audit:** Audited 11,784 images in the primary public PCOS ultrasound dataset, removing **7,788 exact duplicates (66.1%)** and **1,140 near-duplicate label conflicts (27 groups)** to retain **2,856 deduplicated images across 1,342 disjoint visual groups** for strict group-aware 70/15/15 splits.
- **Two-Stage Calibrated Hybrid Logit Fusion:** Combines **9 backbones** across **3 architectural families** (Convolutional, Vision Transformer, and Detection-derived proxy backbones) via temperature-scaled logits, within-family simplex fusion (Stage A), and 5-fold out-of-fold across-family fusion with bounded Platt scaling (Stage B).
- **Rigorous 15-Run Multi-Seed Evaluation:** Evaluated across 5 group-split seeds (`42, 85, 128, 171, 214`) x 3 training seeds (`42, 100, 2026`), achieving **94.71% accuracy**, **0.9637 F1**, **0.9929 AUC**, and **0.0528 ECE**.
- **Shortcut & Domain-Shift Transparency:** Demonstrates that metadata-only Random Forests hit **1.0000 AUC** on raw public files due to format/resolution artifacts, and documents severe cross-hospital domain shift across three independent external cohorts (AUC **1.0000** on Disjoint Kaggle vs. **0.6346** on Fatemieh Hospital mirror and **0.4323** on PCOSGen).
- **Blinded Dual-Radiologist Interpretability Review:** Two independent clinicians reviewed **50 blinded Grad-CAM/Grad-CAM++ panels**, reaching **98.0% observed agreement** ($\kappa = 0.960$, 95% CI `0.872` to `1.000`). All 50 review panels, blinded sheets, and answer keys are included in `clinician_review_pack_for_doctors/`.
- **19.0x Faster Edge-Ready Distillation:** Compresses the 397.3M-parameter teacher into a **25.9M-parameter ResNet50-d student** (96.98% accuracy vs. 97.36% teacher; **2.86 ms/image** at batch size 1, **0.82 ms/image** at batch size 32).

---

## Architecture and Calibrated Fusion

HyConDViT-Net pairs a **two-stage fine-tuning schedule** (Stage 1: frozen cached features for head warm-up; Stage 2: selective upper-stage fine-tuning with Focal loss $\gamma=1.5$, label smoothing `0.05`, and class-balanced sampling) with a **two-stage calibrated logit fusion pipeline** collapsed into a single weighted logit sum plus a single Platt calibration transform $(T, b)$.

```mermaid
flowchart LR
    Input["Ultrasound Image<br/>224 x 224 Standardised"] --> Audit["Group-Disjoint Split<br/>No Exact / Near-Dup Leakage"]
    Audit --> CNN["Convolutional Family (3)<br/>ResNet50, DenseNet201, EfficientNet-B5"]
    Audit --> ViT["Transformer Family (3)<br/>ViT-Base/16, Swin-Base, PiT-B"]
    Audit --> Det["Detection-Proxy Family (3)<br/>ResNet50-d, EfficientNet-B4, ECA-ResNet50-d"]

    CNN --> StageA1["Stage A: Temp Scaling +<br/>Within-Family Simplex + Platt"]
    ViT --> StageA2["Stage A: Temp Scaling +<br/>Within-Family Simplex + Platt"]
    Det --> StageA3["Stage A: Temp Scaling +<br/>Within-Family Simplex + Platt"]

    StageA1 --> StageB["Stage B: 5-Fold Val OOF<br/>Across-Family Simplex + Platt (T, b)"]
    StageA2 --> StageB
    StageA3 --> StageB

    StageB --> Thresh["Operating Thresholds<br/>F1 (0.28), Youden J (0.28), Se>=0.95 (0.355)"]
    StageB --> KD["Knowledge Distillation<br/>ResNet50-d Student (25.9M, 19.0x faster)"]
```

### Nine Backbone Specifications

| Family | Backbone | `timm` Identifier | Feature Dim ($d_f$) | Stage 2 Unfrozen Modules |
| :--- | :--- | :--- | :---: | :--- |
| **Convolutional** | ResNet50 | `resnet50` | 2048 | `layer3`, `layer4` |
| **Convolutional** | DenseNet201 | `densenet201` | 1920 | Dense blocks 3-4, transition 3, `norm5` |
| **Convolutional** | EfficientNet-B5 | `tf_efficientnet_b5` | 2048 | Last 2 block stages, conv head, `bn2` |
| **Transformer** | ViT-Base/16 | `vit_base_patch16_224` | 768 | Last 4 transformer blocks, `norm` |
| **Transformer** | Swin-Base | `swin_base_patch4_window7_224` | 1024 | Last 2 stages, `norm` |
| **Transformer** | PiT-B | `pit_b_224` | 1024 | Last 2 transformer stages, `norm` |
| **Detection-Proxy\*** | ResNet50-d (RT-DETR) | `resnet50d` | 2048 | `layer3`, `layer4` |
| **Detection-Proxy\*** | EfficientNet-B4 (YOLO-NAS) | `tf_efficientnet_b4` | 1792 | Last 2 block stages, conv head, `bn2` |
| **Detection-Proxy\*** | ECA-ResNet50-d (EfficientDet) | `ecaresnet50d` | 2048 | `layer3`, `layer4` |

> [!NOTE]
> \*Detection-derived proxy backbones are initialized from ImageNet classification weights only (no detection head, FPN, or localization loss), isolating backbone inductive bias from object-detection supervision.

<details>
<summary><strong>Training &amp; Calibration Hyperparameters (Click to expand)</strong></summary>

- **Input &amp; Batching:** `224 x 224` RGB, batch size `32`, class-balanced sampling with replacement, no test-time augmentation (TTA).
- **Optimizer &amp; Loss:** `AdamW` (weight decay `3e-4`), cosine annealing, gradient clipping `<= 1.0`, Focal loss ($\gamma = 1.5$, label smoothing `0.05`), base head dropout $\delta = 0.45$.
- **Stage 1 (Frozen Cached Features):** Up to `30` epochs, early-stopping patience `6`, head LR `3e-4`.
- **Stage 2 (Selective Fine-Tuning):** `12` epochs, backbone LR `3e-5`, head LR `6e-5`, best checkpoint selected by `val AUC - 0.03 * NLL`.
- **Calibration &amp; Thresholding:** Member temperatures $\tau_i \in [0.75, 10]$ via L-BFGS on validation NLL; bounded Platt scaling ($T_f \in [0.75, 5]$, $b_f \in [-1.5, 1.5]$); 141-point threshold grid in `[0.15, 0.85]`. On the retained reference run (`mc5_s214_tr100`): $\theta_{F_1} = 0.28$, $\theta_J = 0.28$, $\theta_{\mathrm{Se} \ge 0.95} = 0.355$.
- **Precision &amp; Determinism:** `bfloat16` AMP, deterministic cuDNN kernels, fixed seeds. Full end-to-end notebook runtime: **3.74 hours** on a single NVIDIA GeForce RTX 5070 (12 GB VRAM; peak PyTorch allocation `4.14 GB` during Swin-Base fine-tuning).

</details>

---

## Dataset Integrity Audit

Before any training or evaluation, all four public ultrasound cohorts were audited for exact duplicates, cross-dataset overlaps, and near-duplicate label conflicts via perceptual hashing and visual grouping.

| Cohort | Source | Readable | Removed (Duplicates / Overlaps / Conflicts) | Retained Images | Disjoint Groups | Class Split (PCOM+ / Non-PCOM) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **Primary (PCOS XAI)** | [Kaggle](https://www.kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset) | 11,784 | 7,788 exact dups (66.1%) + 1,140 near-dup conflicts (27 groups) | **2,856** | **1,342** | 2,156 / 700 |
| **External 1 (Disjoint Kaggle)** | [Kaggle](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images) | 1,922 | 2 exact dups + 1,023 exact &amp; 328 near overlaps with primary (70.4%) | **569** | **501** | 177 / 392 |
| **External 2 (Fatemieh Mirror)** | [GitHub](https://github.com/HananSaadat/ovarian_ultrasound_dataset) / [Kaggle](https://www.kaggle.com/datasets/samihamuntahamahin/ovarian-condition-dataset) | 301 | 2 exact dups + 1 near overlap + 2 near-dup conflicts (1 group) | **296** | **290** | 114 / 182 |
| **External 3 (PCOSGen Test)** | [Zenodo](https://zenodo.org/records/14591782) | 1,468 | 8 exact conflicts + 15 exact dups + 18 exact &amp; 962 near overlaps (67.8%) + 48 near-dup conflicts (15 groups) | **417** | **289** | 56 / 361 |

Primary dataset splits use a **70 / 15 / 15 group-disjoint partition** (`939` train / `201` validation / `202` test groups; `372` to `530` test images across the 5 split seeds).

---

## Experimental Results

### 15-Run Multi-Seed Benchmark (Mean +/- SD)

| Model / Family | Backbones | Accuracy | Sensitivity | Specificity | F1 Score | ROC-AUC | ECE | Brier | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HyConDViT-Net** | **9** | **0.9471 +/- 0.0196** | 0.9492 +/- 0.0266 | **0.9391 +/- 0.0487** | 0.9637 +/- 0.0145 | **0.9929 +/- 0.0055** | 0.0528 +/- 0.0168 | 0.0458 +/- 0.0176 | 0.1321 +/- 0.0481 |
| **Trans-Fusion** | 3 | **0.9477 +/- 0.0207** | **0.9505 +/- 0.0293** | 0.9388 +/- 0.0493 | **0.9640 +/- 0.0153** | 0.9926 +/- 0.0057 | **0.0514** | **0.0450** | **0.1305** |
| **HyConViT-Net** | 6 | 0.9458 +/- 0.0203 | - | - | 0.9625 | 0.9928 | 0.0519 | - | - |
| **Det-Fusion** | 3 | 0.9426 +/- 0.0224 | - | - | 0.9600 | 0.9921 | 0.0567 | - | - |
| **CNN-Fusion** | 3 | 0.9374 +/- 0.0199 | - | - | 0.9566 | 0.9894 | 0.0589 | - | - |
| *Best Single (PiT-B)* | 1 | 0.9304 +/- 0.0223 | - | - | - | 0.9934 | - | - | - |
| *Weakest Single (ResNet50)* | 1 | 0.8641 +/- 0.0292 | - | - | - | 0.9742 | - | - | - |

### Component Ablation (HyConDViT-Net, 15-Run Mean)

| Variant | Description | Threshold | Accuracy | ECE | Brier | NLL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **U** | Uniform unweighted average | 0.50 | 0.9223 | 0.0973 | 0.0495 | 0.1757 |
| **W** | Learned simplex weights + Platt (no member temps) | 0.50 | 0.9310 | 0.0534 | **0.0431** | **0.1263** |
| **C** | Full calibrated fusion (with member temp scaling) | 0.50 | 0.9320 | **0.0528** | 0.0458 | 0.1321 |
| **C ($F_1$)** | Full calibrated + validation $F_1$ threshold | $\theta_{F_1}$ | **0.9471** | 0.0528 | 0.0458 | 0.1321 |
| **C ($J$)** | Full calibrated + Youden's $J$ threshold | $\theta_J$ | 0.9393 | 0.0528 | 0.0458 | 0.1321 |
| **C (95)** | Full calibrated + high-sensitivity ($\mathrm{Se} \ge 0.95$) threshold | $\theta_{95}$ | 0.9392 | 0.0528 | 0.0458 | 0.1321 |

### Shortcut & Confounding Controls

- **Metadata-Only Baselines (5 splits):** Random Forest using only `(Width, Height, File KB)` and Random Forest using 9 image-file descriptors both reached **1.0000 Accuracy** and **1.0000 AUC**; Logistic Regression on 9 descriptors reached **0.9927 Accuracy** and **0.9737 AUC**, confirming strong non-clinical file shortcuts in raw public PCOS datasets.
- **Masking & Standardisation Stress Test (Retained HyConDViT-Net, $N=530$):**
  - Standardised input: **0.9736 Accuracy** (AUC `0.9979`)
  - Unstandardised input: **0.9491 Accuracy**
  - Central 50% masked (ovarian parenchyma removed): **0.9623 Accuracy** (Specificity `1.0000`)
  - Outside central 60% masked (border annotations removed): **0.9698 Accuracy**

---

## Triple External Validation

To test true clinical generalization without dataset overlap, both the retained reference model (`mc5_s214_tr100`) and all 15 multi-seed runs were evaluated on three strictly deduplicated external cohorts.

| External Cohort | $N$ | Retained Accuracy | Retained Specificity | Retained ROC-AUC [95% CI] | Retained ECE | 15-Run Accuracy | 15-Run ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **External 1: Disjoint Kaggle** | 569 | **0.9684** | - | **1.0000** `[1.000, 1.000]` | 0.0648 | 0.9427 +/- 0.0336 | 1.0000 |
| **External 2: Fatemieh Mirror** | 296 | 0.3919 | 0.0110 | **0.6346** `[0.569, 0.702]` | 0.5104 | 0.3854 +/- 0.0012 | 0.6048 +/- 0.0259 |
| **External 3: PCOSGen Test** | 417 | 0.1535 | 0.0222 | **0.4323** `[0.368, 0.492]` | 0.8331 | 0.1541 +/- 0.0039 | 0.4872 +/- 0.0808 |

> [!TIP]
> **Takeaway:** Near-perfect internal and same-ecosystem Kaggle metrics (`0.9929` and `1.0000` AUC) do **not** guarantee cross-hospital generalization. Severe specificity collapse (`0.0110` to `0.0222`) on independent clinical cohorts highlights the necessity of multi-center training, site-specific recalibration, and strict shortcut auditing before clinical deployment.

---

## Blinded Radiological Review

Two independent clinicians from **Cumilla Medical College and Hospital** (**Dr. Ummy Habiba Rekha** and **Dr. Tanjina Jerin**) evaluated **50 blinded attribution panels** (`15 TP`, `16 TN`, `10 Borderline`, `7 FN`, `2 FP`) without access to ground-truth labels or model predictions.

| Metric | Value | Breakdown of Plausible Panels |
| :--- | :---: | :--- |
| **Observed Inter-Rater Agreement** | **98.0%** (49 / 50) | **True Positives (TP):** 13 / 15 |
| **Cohen's Kappa ($\kappa$)** | **0.960** (95% CI `0.872` to `1.000`) | **True Negatives (TN):** 4 / 16 |
| **PABAK / Gwet's AC1** | **0.960** / **0.960** | **Borderline Cases:** 3 / 10 |
| **Overall Consensus** | 22 Plausible, 27 Implausible, 1 Disagreement | **Errors (FN + FP):** 2 / 9 |

All 50 blinded case images (`CASE_01.png` through `CASE_50.png`), the blinded scoring sheet (`clinician_review_blinded_sheet.csv`), and the unblinded key (`clinician_review_answer_key.csv`) are provided in [`clinician_review_pack_for_doctors/`](clinician_review_pack_for_doctors/).

---

## Knowledge Distillation and Inference Latency

To enable practical single-model deployment without sacrificing calibration, the 9-backbone teacher (`397.3 M` parameters) was distilled into a single **ResNet50-d student** (`25.9 M` parameters).

| Model | Parameters | Accuracy | ECE | Latency (BS = 1) | Latency (BS = 32) | Speedup (BS = 1 / BS = 32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (HyConDViT-Net)** | 397.3 M | 0.9736 | 0.0338 | 54.46 ms/img | 6.32 ms/img | 1.0x / 1.0x |
| **Distilled Student (ResNet50-d)** | **25.9 M** | **0.9698** | **0.0343** | **2.86 ms/img** | **0.82 ms/img** | **19.0x / 7.7x** |
| *Standalone ResNet50-d (No KD)* | 25.9 M | 0.9302 | 0.0862 | 2.86 ms/img | 0.82 ms/img | 19.0x / 7.7x |

---

## Repository Structure

```text
HyConDVitNet-PCOS/
├── HyConDViT_Net_PCOS_v4_Revision_Update.ipynb   # Primary v4 major-revision notebook (full pipeline)
├── HyConDViT_Net_PCOS_v4_Revision_Update.html    # Rendered static HTML export of the v4 notebook
├── clinician_review_pack_for_doctors/            # Blinded radiological review package
│   ├── clinician_review_blinded_sheet.csv        # Blinded clinician scoring form
│   ├── clinician_review_answer_key.csv           # Unblinded case mapping & ground truth
│   └── clinician_review_v4_final/                # CASE_01.png ... CASE_50.png attribution panels
├── requirements.txt                              # Python dependencies
└── README.md                                     # Project documentation
```

<details>
<summary><strong>Archived v3 &amp; Exploratory Notebooks (Click to expand)</strong></summary>

The repository also retains earlier development and v3 submission notebooks for historical provenance:
- `HyConDViT_Net_PCOS_v3_Main.ipynb`
- `HyConDViT_Net_PCOS_v3_Main (3).ipynb`
- `HyConDViT_Net_PCOS_v3_Optimized (1).ipynb`
- `HyConViT_Net_PCOS_Extended.ipynb`
- `mcnemar-s-test.ipynb`
- `pcos-extended.ipynb`
- `pcos-xtended-optimized.ipynb`

For all results reported in the revised manuscript, use **`HyConDViT_Net_PCOS_v4_Revision_Update.ipynb`**.

</details>

---

## Quick Start

### Tested Environment

- **OS &amp; Hardware:** Linux workstation, NVIDIA GeForce RTX 5070 (12 GB VRAM; peak allocation `4.14 GB`)
- **Software Stack:** [Python](https://www.python.org/) `3.14.10`, [PyTorch](https://pytorch.org/) `2.15.0+cu132` with [CUDA](https://developer.nvidia.com/cuda-zone) `13`, [timm](https://github.com/huggingface/pytorch-image-models) `1.0.32`, `kagglehub 1.0.3`

### Setup &amp; Execution

```bash
git clone https://github.com/evanmahmud/HyConDVitNet-PCOS.git
cd HyConDVitNet-PCOS
pip install -r requirements.txt
jupyter notebook HyConDViT_Net_PCOS_v4_Revision_Update.ipynb
```

To inspect every output table, plot, and audit metric without re-running the 3.74-hour GPU pipeline, open `HyConDViT_Net_PCOS_v4_Revision_Update.html` directly in any web browser.

---

## Authors &amp; Affiliations

| Author | Affiliation | Contact |
| :--- | :--- | :--- |
| **Md Kawser Islam** | Faculty of Science, Deakin University, Victoria, Australia | `s225586507@deakin.edu.au` |
| **Md Mahmudul Hoque\*** | Resndevs Lab, Cumilla, Bangladesh &amp; Dept. of CSE, Comilla University, Cumilla, Bangladesh | `cse.mahmud.evan@gmail.com` |
| **Md. Saiful Islam** | Dept. of ICE, Noakhali Science and Technology University, Noakhali, Bangladesh | `saif.ice24@gmail.com` |
| **Md. Sourav Talukder** | Dept. of Green Energy Technology, Pondicherry University, India &amp; Dept. of EEE, United International University, Dhaka, Bangladesh | `souravccnust@gmail.com` |
| **Abdullah Rakib Akand** | Dept. of CSE, Asian University of Bangladesh &amp; Hybrid Computational Intelligence Lab, Research and Innovation (PAARI), Dhaka, Bangladesh | `abdullahrakib@aub.ac.bd` |
| **Ohidujjaman** | Dept. of CSE, United International University, Dhaka, Bangladesh | `ohidujjaman@cse.uiu.ac.bd` |
| **Mahmudul Hasan\*** | Dept. of CSE, Comilla University, Cumilla, Bangladesh | `mh@cou.ac.bd` |

*\*Corresponding authors.*

---

## Citation

If you use this codebase, data-auditing protocol, or blinded clinician review pack in your research, please cite:

```bibtex
@article{islam2026hycondvitnet,
  title   = {HyConDViT-Net: Calibrated hybrid neural logit fusion for polycystic ovarian morphology classification in ultrasonography},
  author  = {Islam, Md Kawser and Hoque, Md Mahmudul and Islam, Md. Saiful and Talukder, Md. Sourav and Akand, Abdullah Rakib and Ohidujjaman and Hasan, Mahmudul},
  journal = {Discover Artificial Intelligence},
  year    = {2026},
  note    = {Major Revision},
  url     = {https://github.com/evanmahmud/HyConDVitNet-PCOS}
}
```
