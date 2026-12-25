<div align="center">

<img src="assets/banner.svg" alt="HyConDViT-Net: Calibrated hybrid neural logit fusion for polycystic ovarian morphology classification in ultrasonography" width="100%"/>

<br/><br/>

<p>
  <a href="#-key-highlights">✨ Highlights</a> &nbsp;&middot;&nbsp;
  <a href="#-architecture-and-calibrated-fusion">🏗️ Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#-dataset-integrity-audit">🛡️ Data Audit</a> &nbsp;&middot;&nbsp;
  <a href="#-experimental-results">📊 Results</a> &nbsp;&middot;&nbsp;
  <a href="#-triple-external-validation">🌍 External Validation</a> &nbsp;&middot;&nbsp;
  <a href="#-blinded-radiological-review">🩺 Clinician Review</a> &nbsp;&middot;&nbsp;
  <a href="#-knowledge-distillation-and-inference-latency">⚡ Distillation</a> &nbsp;&middot;&nbsp;
  <a href="#-repository-structure">📁 Repository</a> &nbsp;&middot;&nbsp;
  <a href="#-quick-start">🚀 Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#-citation">📚 Citation</a>
</p>

<img src="assets/kpi-cards.svg" alt="HyConDViT-Net Headline Metrics: 0.9929 ROC-AUC, 66.1% Duplicates Purged, 0.960 Kappa, 19.0x Speedup" width="100%"/>

</div>

<br/>

> [!IMPORTANT]
> **🩺 Clinical Scope (PCOM vs. PCOS):** Ultrasound imaging alone evaluates **polycystic ovarian morphology (PCOM)**, which is one component of the Rotterdam criteria. It is **not** a standalone clinical diagnosis of polycystic ovary syndrome (PCOS), which also requires hyperandrogenism and/or ovulatory dysfunction. Every experiment, evaluation, and clinical disclaimer in this repository reflects PCOM classification.

---

## ✨ Key Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🛡️ Leakage-Free Data Integrity Audit</h3>
      Audited <strong>11,784</strong> images in the primary public ultrasound dataset, purging <strong>7,788 exact duplicates (66.1%)</strong> and <strong>1,140 near-duplicate label conflicts (27 groups)</strong> to retain <strong>2,856 clean images</strong> across <strong>1,342 disjoint visual groups</strong>.
    </td>
    <td width="50%" valign="top">
      <h3>🧠 Two-Stage Calibrated Hybrid Fusion</h3>
      Fuses <strong>9 backbones</strong> across <strong>3 architectural families</strong> (CNN, Vision Transformer, Detection-proxy) via temperature-scaled logits, within-family simplex fusion (Stage A), and 5-fold OOF across-family Platt calibration (Stage B).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>📊 15-Run Multi-Seed Rigor</h3>
      Evaluated across <code>5 split seeds x 3 training seeds = 15 runs</code> with strict 70/15/15 group splits, achieving <strong>94.71% accuracy</strong>, <strong>0.9637 F1</strong>, <strong>0.9929 ROC-AUC</strong>, and <strong>0.0528 ECE</strong>.
    </td>
    <td width="50%" valign="top">
      <h3>🔍 Shortcut &amp; Domain-Shift Transparency</h3>
      Exposes metadata-only Random Forests hitting <strong>1.0000 AUC</strong> on raw public files and reports honest cross-hospital generalization across <strong>3 external cohorts</strong> (AUC <code>1.0000</code> Kaggle vs. <code>0.6346</code> Fatemieh and <code>0.4323</code> PCOSGen).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🩺 Blinded Dual-Radiologist Review</h3>
      Two independent clinicians scored <strong>50 blinded Grad-CAM/Grad-CAM++ panels</strong> with <strong>98.0% agreement</strong> (<code>kappa = 0.960</code>). All 50 panels, blinded sheets, and answer keys are included in this repo.
    </td>
    <td width="50%" valign="top">
      <h3>⚡ 19.0x Faster Edge-Ready Distillation</h3>
      Compresses the <strong>397.3M</strong>-parameter teacher into a <strong>25.9M</strong> ResNet50-d student retaining <strong>96.98% accuracy</strong> (vs. 97.36% teacher) at just <strong>2.86 ms/image</strong> (BS=1) and <strong>0.82 ms/image</strong> (BS=32).
    </td>
  </tr>
</table>

---

## 🏗️ Architecture and Calibrated Fusion

HyConDViT-Net pairs a **two-stage fine-tuning schedule** (Stage 1: frozen cached features for head warm-up; Stage 2: selective upper-stage fine-tuning with Focal loss $\gamma=1.5$, label smoothing `0.05`, and class-balanced sampling) with a **two-stage calibrated logit fusion pipeline** collapsed into a single weighted logit sum plus one bounded Platt transform $(T, b)$.

```mermaid
flowchart LR
    Input["🖼️ Ultrasound Image<br/>224 x 224 Standardised"]:::io --> Audit["🛡️ Group-Disjoint Split<br/>Zero Duplicate Leakage"]:::audit
    Audit --> CNN["🔷 Convolutional Family (3)<br/>ResNet50 · DenseNet201 · EfficientNet-B5"]:::cnn
    Audit --> ViT["🟣 Transformer Family (3)<br/>ViT-Base/16 · Swin-Base · PiT-B"]:::vit
    Audit --> Det["🟠 Detection-Proxy Family (3)<br/>ResNet50-d · EfficientNet-B4 · ECA-ResNet50-d"]:::det

    CNN --> StageA1["⚙️ Stage A: Temp + Simplex + Platt"]:::stageA
    ViT --> StageA2["⚙️ Stage A: Temp + Simplex + Platt"]:::stageA
    Det --> StageA3["⚙️ Stage A: Temp + Simplex + Platt"]:::stageA

    StageA1 --> StageB["🎯 Stage B: 5-Fold Val OOF<br/>Across-Family Simplex + Platt (T, b)"]:::stageB
    StageA2 --> StageB
    StageA3 --> StageB

    StageB --> Thresh["📏 Operating Thresholds<br/>F1 (0.28) · Youden J (0.28) · Se>=0.95 (0.355)"]:::out
    StageB --> KD["⚡ Knowledge Distillation<br/>ResNet50-d Student (25.9M · 19.0x faster)"]:::kd

    classDef io fill:#0F172A,stroke:#38BDF8,stroke-width:2px,color:#F8FAFC
    classDef audit fill:#1E293B,stroke:#F59E0B,stroke-width:2px,color:#FEF3C7
    classDef cnn fill:#0C4A6E,stroke:#38BDF8,stroke-width:1.5px,color:#E0F2FE
    classDef vit fill:#3B0764,stroke:#C084FC,stroke-width:1.5px,color:#F3E8FF
    classDef det fill:#431407,stroke:#FB923C,stroke-width:1.5px,color:#FFEDD5
    classDef stageA fill:#1E293B,stroke:#94A3B8,stroke-width:1.5px,color:#E2E8F0
    classDef stageB fill:#172554,stroke:#60A5FA,stroke-width:2px,color:#DBEAFE
    classDef out fill:#064E3B,stroke:#34D399,stroke-width:2px,color:#D1FAE5
    classDef kd fill:#134E4A,stroke:#2DD4BF,stroke-width:2px,color:#CCFBF1
```

### 🧩 Nine Backbone Specifications

| Family | Backbone | `timm` Identifier | Feature Dim ($d_f$) | Stage 2 Unfrozen Modules |
| :--- | :--- | :--- | :---: | :--- |
| 🔷 **Convolutional** | ResNet50 | `resnet50` | `2048` | `layer3`, `layer4` |
| 🔷 **Convolutional** | DenseNet201 | `densenet201` | `1920` | Dense blocks 3-4, transition 3, `norm5` |
| 🔷 **Convolutional** | EfficientNet-B5 | `tf_efficientnet_b5` | `2048` | Last 2 block stages, conv head, `bn2` |
| 🟣 **Transformer** | ViT-Base/16 | `vit_base_patch16_224` | `768` | Last 4 transformer blocks, `norm` |
| 🟣 **Transformer** | Swin-Base | `swin_base_patch4_window7_224` | `1024` | Last 2 stages, `norm` |
| 🟣 **Transformer** | PiT-B | `pit_b_224` | `1024` | Last 2 transformer stages, `norm` |
| 🟠 **Detection-Proxy\*** | ResNet50-d (RT-DETR) | `resnet50d` | `2048` | `layer3`, `layer4` |
| 🟠 **Detection-Proxy\*** | EfficientNet-B4 (YOLO-NAS) | `tf_efficientnet_b4` | `1792` | Last 2 block stages, conv head, `bn2` |
| 🟠 **Detection-Proxy\*** | ECA-ResNet50-d (EfficientDet) | `ecaresnet50d` | `2048` | `layer3`, `layer4` |

> [!NOTE]
> \*Detection-derived proxy backbones are initialized from ImageNet classification weights only (no detection head, FPN, or localization loss), cleanly isolating backbone inductive bias from object-detection supervision.

<details>
<summary><b>⚙️ Full Training, Calibration &amp; Runtime Specifications (Click to expand)</b></summary>

- **🖼️ Input &amp; Batching:** `224 x 224` RGB, batch size `32`, class-balanced sampling with replacement, no test-time augmentation (TTA).
- **📉 Optimizer &amp; Loss:** `AdamW` (weight decay `3e-4`), cosine annealing, gradient clipping `<= 1.0`, Focal loss ($\gamma = 1.5$, label smoothing `0.05`), base head dropout $\delta = 0.45$.
- **🧊 Stage 1 (Frozen Cached Features):** Up to `30` epochs, early-stopping patience `6`, head LR `3e-4`.
- **🔥 Stage 2 (Selective Fine-Tuning):** `12` epochs, backbone LR `3e-5`, head LR `6e-5`, best checkpoint selected by `val AUC - 0.03 * NLL`.
- **🎯 Calibration &amp; Thresholding:** Member temperatures $\tau_i \in [0.75, 10]$ via L-BFGS on validation NLL; bounded Platt scaling ($T_f \in [0.75, 5]$, $b_f \in [-1.5, 1.5]$); 141-point threshold grid in `[0.15, 0.85]`. On the retained reference run (`mc5_s214_tr100`): $\theta_{F_1} = 0.28$, $\theta_J = 0.28$, $\theta_{\mathrm{Se} \ge 0.95} = 0.355$.
- **💻 Precision &amp; Compute:** `bfloat16` AMP, deterministic cuDNN kernels, fixed seeds. Full end-to-end notebook runtime: **3.74 hours** on a single NVIDIA GeForce RTX 5070 (12 GB VRAM; peak PyTorch allocation `4.14 GB` during Swin-Base fine-tuning).

</details>

---

## 🛡️ Dataset Integrity Audit

Before training or evaluation, all four public ultrasound cohorts were audited for exact duplicates, cross-dataset overlaps, and near-duplicate label conflicts via perceptual hashing and visual grouping.

| Cohort | Source | Readable | Purged (Duplicates / Overlaps / Conflicts) | Retained | Disjoint Groups | PCOM+ / Non-PCOM |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 🏥 **Primary (PCOS XAI)** | [Kaggle](https://www.kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset) | `11,784` | 7,788 exact dups (`66.1%`) + 1,140 near-dup conflicts (27 groups) | **2,856** | **1,342** | `2,156 / 700` |
| 🌐 **External 1 (Disjoint Kaggle)** | [Kaggle](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images) | `1,922` | 2 exact dups + 1,023 exact &amp; 328 near overlaps with primary (`70.4%`) | **569** | **501** | `177 / 392` |
| 🏥 **External 2 (Fatemieh Mirror)** | [GitHub](https://github.com/HananSaadat/ovarian_ultrasound_dataset) / [Kaggle](https://www.kaggle.com/datasets/samihamuntahamahin/ovarian-condition-dataset) | `301` | 2 exact dups + 1 near overlap + 2 near-dup conflicts (1 group) | **296** | **290** | `114 / 182` |
| 🧪 **External 3 (PCOSGen Test)** | [Zenodo](https://zenodo.org/records/14591782) | `1,468` | 8 exact conflicts + 15 exact dups + 18 exact &amp; 962 near overlaps (`67.8%`) + 48 near-dup conflicts (15 groups) | **417** | **289** | `56 / 361` |

Primary dataset splits use a strict **70 / 15 / 15 group-disjoint partition** (`939` train / `201` validation / `202` test groups; `372` to `530` test images across the 5 split seeds `[42, 85, 128, 171, 214]`).

---

## 📊 Experimental Results

### 🏆 15-Run Multi-Seed Benchmark (Mean +/- SD)

| Model / Family | Backbones | Accuracy | Sensitivity | Specificity | F1 Score | ROC-AUC | ECE | Brier | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **HyConDViT-Net** | **9** | **0.9471 +/- 0.0196** | 0.9492 +/- 0.0266 | **0.9391 +/- 0.0487** | 0.9637 +/- 0.0145 | **0.9929 +/- 0.0055** | 0.0528 +/- 0.0168 | 0.0458 +/- 0.0176 | 0.1321 +/- 0.0481 |
| 🥈 **Trans-Fusion** | 3 | **0.9477 +/- 0.0207** | **0.9505 +/- 0.0293** | 0.9388 +/- 0.0493 | **0.9640 +/- 0.0153** | 0.9926 +/- 0.0057 | **0.0514** | **0.0450** | **0.1305** |
| 🥉 **HyConViT-Net** | 6 | 0.9458 +/- 0.0203 | - | - | 0.9625 | 0.9928 | 0.0519 | - | - |
| 🟠 **Det-Fusion** | 3 | 0.9426 +/- 0.0224 | - | - | 0.9600 | 0.9921 | 0.0567 | - | - |
| 🔷 **CNN-Fusion** | 3 | 0.9374 +/- 0.0199 | - | - | 0.9566 | 0.9894 | 0.0589 | - | - |
| ⭐ *Best Single (PiT-B)* | 1 | 0.9304 +/- 0.0223 | - | - | - | 0.9934 | - | - | - |
| 🔻 *Weakest Single (ResNet50)* | 1 | 0.8641 +/- 0.0292 | - | - | - | 0.9742 | - | - | - |

### 🔬 Component Ablation (HyConDViT-Net, 15-Run Mean)

| Variant | Description | Threshold | Accuracy | ECE | Brier | NLL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **U** | Uniform unweighted average | `0.50` | 0.9223 | 0.0973 | 0.0495 | 0.1757 |
| **W** | Learned simplex weights + Platt (no member temps) | `0.50` | 0.9310 | 0.0534 | **0.0431** | **0.1263** |
| **C** | Full calibrated fusion (with member temp scaling) | `0.50` | 0.9320 | **0.0528** | 0.0458 | 0.1321 |
| **C ($F_1$)** | Full calibrated + validation $F_1$ threshold | $\theta_{F_1}$ | **0.9471** | 0.0528 | 0.0458 | 0.1321 |
| **C ($J$)** | Full calibrated + Youden's $J$ threshold | $\theta_J$ | 0.9393 | 0.0528 | 0.0458 | 0.1321 |
| **C (95)** | Full calibrated + high-sensitivity ($\mathrm{Se} \ge 0.95$) threshold | $\theta_{95}$ | 0.9392 | 0.0528 | 0.0458 | 0.1321 |

### 🚨 Shortcut &amp; Confounding Controls

- **Metadata-Only Baselines (5 splits):** Random Forest using only `(Width, Height, File KB)` and Random Forest using 9 file descriptors both reached **1.0000 Accuracy** and **1.0000 AUC**; Logistic Regression on 9 descriptors reached **0.9927 Accuracy** and **0.9737 AUC**, confirming strong non-clinical file shortcuts in raw public PCOS datasets.
- **Masking &amp; Standardisation Stress Test (Retained HyConDViT-Net, $N=530$):**
  - ✅ **Standardised input:** `0.9736` Accuracy (AUC `0.9979`)
  - ⚠️ **Unstandardised input:** `0.9491` Accuracy
  - 🧪 **Central 50% masked** (ovarian parenchyma removed): `0.9623` Accuracy (Specificity `1.0000`)
  - 🧪 **Outside central 60% masked** (border annotations removed): `0.9698` Accuracy

---

## 🌍 Triple External Validation

To test true clinical generalization with zero dataset overlap, both the retained reference model (`mc5_s214_tr100`) and all 15 multi-seed runs were evaluated on three strictly deduplicated external cohorts.

| External Cohort | $N$ | Retained Acc | Retained Spec | Retained ROC-AUC [95% CI] | Retained ECE | 15-Run Acc | 15-Run ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **External 1: Disjoint Kaggle** | `569` | **0.9684** | - | **1.0000** `[1.000, 1.000]` | `0.0648` | `0.9427 +/- 0.0336` | `1.0000` | ✅ Same Ecosystem |
| **External 2: Fatemieh Mirror** | `296` | `0.3919` | `0.0110` | **0.6346** `[0.569, 0.702]` | `0.5104` | `0.3854 +/- 0.0012` | `0.6048 +/- 0.0259` | ⚠️ Severe Shift |
| **External 3: PCOSGen Test** | `417` | `0.1535` | `0.0222` | **0.4323** `[0.368, 0.492]` | `0.8331` | `0.1541 +/- 0.0039` | `0.4872 +/- 0.0808` | 🚨 Severe Shift |

> [!TIP]
> **💡 Key Scientific Takeaway:** Near-perfect internal and same-ecosystem Kaggle metrics (`0.9929` and `1.0000` AUC) do **not** guarantee cross-hospital generalization. Specificity collapse (`0.0110` to `0.0222`) on independent clinical cohorts highlights why multi-center training, site-specific recalibration, and shortcut audits are mandatory before clinical deployment.

---

## 🩺 Blinded Radiological Review

Two independent clinicians from **Cumilla Medical College and Hospital** (**Dr. Ummy Habiba Rekha** and **Dr. Tanjina Jerin**) evaluated **50 blinded attribution panels** (`15 TP`, `16 TN`, `10 Borderline`, `7 FN`, `2 FP`) without access to ground-truth labels or model predictions.

| Inter-Rater Metric | Score | Plausibility Breakdown by Case Type |
| :--- | :---: | :--- |
| 🤝 **Observed Agreement** | **98.0%** (`49 / 50`) | ✅ **True Positives (TP):** `13 / 15` plausible |
| 📈 **Cohen's Kappa ($\kappa$)** | **0.960** (`95% CI: 0.872 - 1.000`) | 🔎 **True Negatives (TN):** `4 / 16` plausible |
| 📐 **PABAK / Gwet's AC1** | **0.960** / **0.960** | ⚖️ **Borderline Cases:** `3 / 10` plausible |
| 🧾 **Overall Consensus** | `22` Plausible · `27` Implausible · `1` Disagreement | ❌ **Errors (FN + FP):** `2 / 9` plausible |

📂 All 50 blinded panels (`CASE_01.png` to `CASE_50.png`), the blinded scoring sheet (`clinician_review_blinded_sheet.csv`), and the unblinded key (`clinician_review_answer_key.csv`) are included in [`clinician_review_pack_for_doctors/`](clinician_review_pack_for_doctors/).

---

## ⚡ Knowledge Distillation and Inference Latency

To make deployment practical without losing calibration, the 9-backbone teacher (`397.3 M` parameters) was distilled into a single **ResNet50-d student** (`25.9 M` parameters).

| Model | Parameters | Accuracy | ECE | Latency (BS = 1) | Latency (BS = 32) | Speedup (BS = 1 / BS = 32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🧠 **Teacher (HyConDViT-Net)** | `397.3 M` | `0.9736` | `0.0338` | `54.46 ms/img` | `6.32 ms/img` | `1.0x / 1.0x` |
| 🚀 **Distilled Student (ResNet50-d)** | **`25.9 M`** | **`0.9698`** | **`0.0343`** | **`2.86 ms/img`** | **`0.82 ms/img`** | **`19.0x / 7.7x`** |
| 🔹 *Standalone ResNet50-d (No KD)* | `25.9 M` | `0.9302` | `0.0862` | `2.86 ms/img` | `0.82 ms/img` | `19.0x / 7.7x` |

---

## 📁 Repository Structure

```text
HyConDVitNet-PCOS/
├── assets/
│   ├── banner.svg                                # Custom dark-mode README hero banner
│   └── kpi-cards.svg                             # 4-column headline metrics visual strip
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
<summary><b>🗄️ Archived v3 &amp; Exploratory Notebooks (Click to expand)</b></summary>

Earlier development and v3 submission notebooks are kept for historical provenance:
- `HyConDViT_Net_PCOS_v3_Main.ipynb`
- `HyConDViT_Net_PCOS_v3_Main (3).ipynb`
- `HyConDViT_Net_PCOS_v3_Optimized (1).ipynb`
- `HyConViT_Net_PCOS_Extended.ipynb`
- `mcnemar-s-test.ipynb`
- `pcos-extended.ipynb`
- `pcos-xtended-optimized.ipynb`

For all results reported in the revised manuscript, run **`HyConDViT_Net_PCOS_v4_Revision_Update.ipynb`**.

</details>

---

## 🚀 Quick Start

### 💻 Tested Environment

- **Hardware:** Linux workstation · NVIDIA GeForce RTX 5070 (`12 GB VRAM`; peak PyTorch allocation `4.14 GB`)
- **Software:** [Python](https://www.python.org/) `3.14.10` · [PyTorch](https://pytorch.org/) `2.15.0+cu132` · [CUDA](https://developer.nvidia.com/cuda-zone) `13` · [timm](https://github.com/huggingface/pytorch-image-models) `1.0.32` · `kagglehub 1.0.3`

### ▶️ Clone &amp; Run

```bash
git clone https://github.com/evanmahmud/HyConDVitNet-PCOS.git
cd HyConDVitNet-PCOS
pip install -r requirements.txt
jupyter notebook HyConDViT_Net_PCOS_v4_Revision_Update.ipynb
```

> [!TIP]
> Want to inspect every table, plot, and audit output immediately without running the 3.74-hour GPU pipeline? Open **`HyConDViT_Net_PCOS_v4_Revision_Update.html`** directly in your browser.

---

## 👥 Authors &amp; Affiliations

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

## 📚 Citation

If you use this codebase, leakage-auditing protocol, or blinded clinician review pack in your research, please cite:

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
