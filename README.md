<div align="center">

# ColpoMIL

**Cross-frame multiple instance learning for colposcopic grading of cervical lesions and HSIL+ biopsy triage**

[![python](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![pytorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)]()
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

ColpoMIL is a **single-stage, cross-frame multiple instance learning (MIL) framework** for
four-grade colposcopic assessment (Normal, LSIL, HSIL, invasive cancer) and calibrated
HSIL+ biopsy triage from routine multi-stain colposcopy examinations (1–6 ordered acetic
acid, Lugol's iodine, and green-filter photographs captured at irregular intervals).
Using one shared attention distribution across all frames and patches, ColpoMIL isolates
focal lesions, contrasts stains and acetic-acid kinetics over time, mitigates missing-iodine
shortcuts via stochastic stain dropout, and optionally fuses routine pre-biopsy clinical
variables (age, HPV genotype, cytology, transformation zone type).

<div align="center">
<img src="assets/figure_1.png" width="92%"/>
<br><em>Overview of the ColpoMIL study design, cohorts, benchmark performance, and clinical safety (paper Fig. 1).</em>
</div>

---

## Architecture & core components

ColpoMIL maps an examination bag of $T$ frames ($1 \le T \le 6$) to four-grade
probabilities and calibrated $P(\text{HSIL+})$ through five tightly coupled components:

| Component | Role | Module |
|---|---|---|
| **Dense Patch Encoder** | Encodes each $384 \times 512$ frame with a shared `DINOv3-ViT-L/16` backbone into $24 \times 32 = 768$ spatial patch tokens ($D = 1{,}024$). | `colpomil/model.py` |
| **Cross-Frame Patch Pooling** | Conditions tokens on stain modality embeddings and dyadic Fourier continuous-time encodings $(\tau_t, \Delta\tau_t)$, then assigns a single gated-attention softmax $\alpha_{t,i}$ across all $T \times 768$ patches. | `colpomil/model.py` |
| **Contrastive Physiological Readout** | Reuses $\alpha_{t,i}$ without extra gates to extract focal Top-16 peak $\mathbf{z}_{\text{peak}}$, acetic-minus-iodine contrast $\Delta_{\text{stain}}$ (with learned prototype $\mathbf{p}_{\text{miss}}$ when iodine is absent), and late-minus-early acetic contrast $\Delta_{\text{kin}}$. | `colpomil/model.py` |
| **Stochastic Stain Dropout** | Randomly withholds all Lugol's iodine frames in paired training examinations ($P_s = 0.25$) to regularize $\mathbf{p}_{\text{miss}}$ and prevent shortcut reliance on stain availability. | `colpomil/dataset.py` |
| **Dual Head & Multimodal Triage** | Multi-sample dropout (5 masks) predicts categorical and cumulative ordinal logits (`ms5` five-view TTA), paired with validation-fitted Platt scaling and L2-regularized clinical fusion (`MultimodalClinicalFusion`). | `colpomil/losses.py`, `colpomil/fusion.py` |

<div align="center">
<img src="assets/figure_2.png" width="90%"/>
<br><em>Single-stage cross-frame patch pooling, contrastive physiological readout, and calibrated triage head (paper Fig. 2).</em>
</div>

---

## Key results

Performance on **Colpo4K** (patient-level locked test set, $n = 843$ examinations; 3-seed mean ± SD where noted) and **chronological validation** (trained on 2023–2024, tested on 2025, $n = 710$):

| Model | Test Acc (%) | Test BalAcc (%) | Test QWK | Test HSIL+ AUC (%) | Test Cancer AUC (%) | 2025 HSIL+ AUC (%) |
|---|---:|---:|---:|---:|---:|---:|
| Clinical variables only | — | — | — | 75.74 | 87.59 | — |
| Two-stage MIL (3 seeds) | 70.74 ± 1.61 | 67.70 ± 2.09 | 0.606 ± 0.016 | 84.28 ± 0.80 | 95.86 ± 0.22 | — |
| Matched ABMIL | 70.46 | 67.60 | 0.613 | 85.51 | 95.93 | — |
| **ColpoMIL (seed 42)** | **72.12** | **70.05** | **0.641** | **86.83** | 95.62 | 85.19 |
| **ColpoMIL (3 seeds)** | 71.61 ± 0.70 | 68.79 ± 1.46 | 0.634 ± 0.008 | 86.64 ± 0.24 | **96.23 ± 0.55** | — |
| **Multimodal ColpoMIL** | — | — | — | **88.39** | **96.76** | **88.01** |

- At a $0.15$ risk threshold on the locked test set, **Multimodal ColpoMIL** missed 2 of 68 cancers and avoided an estimated **43.8 net unnecessary biopsies per 100 examinations** compared with biopsy for all.
- Evaluated zero-shot on **63 European AnnoCerv cases** (176 frames) without local training, ColpoMIL achieved **65.8% Top-16 patch precision** for lesion overlap (**2.61× chance**, $P = 1.8 \times 10^{-10}$).

---

## Installation

```bash
git clone https://github.com/hbchen98/ColpoMIL.git
cd ColpoMIL
pip install -r requirements.txt
```

---

## Data manifest format

Prepare a CSV manifest with one row per examination:

| Column | Description |
|---|---|
| `exam_id` | Unique de-identified examination identifier |
| `patient_id` | Unique de-identified patient identifier (used for patient-level splits and bootstrap) |
| `split` | `train`, `val`, or `test` |
| `grade` | `0` (Normal), `1` (LSIL), `2` (HSIL), `3` (Invasive cancer) |
| `image_paths` | JSON list of image file paths for the examination |
| `modalities` | JSON list of modality codes (`0`: acetic acid, `1`: Lugol's iodine, `2`: green filter) |
| `rel_times` | Optional JSON list of normalized capture times in `[0, 1]` |
| `age`, `hpv`, `tct`, `tz_type` | Optional pre-biopsy clinical variables for `MultimodalClinicalFusion` |

---

## Quick start

### 1. Train ColpoMIL (or Matched ABMIL)

```bash
python train.py \
  --manifest path/to/manifest.csv \
  --out_dir runs/colpomil_seed42 \
  --model colpomil \
  --iodine_dropout_p 0.25 \
  --seed 42
```

For the matched ABMIL comparator:

```bash
python train.py \
  --manifest path/to/manifest.csv \
  --out_dir runs/matched_abmil_seed42 \
  --model abmil \
  --seed 42
```

### 2. Calibration, multimodal triage, DCA, and perturbation stress tests

```bash
python evaluate.py \
  --manifest path/to/manifest.csv \
  --preds_npz runs/colpomil_seed42/predictions.npz \
  --checkpoint runs/colpomil_seed42/best_model.pt \
  --run_stress_tests \
  --out_json runs/colpomil_seed42/clinical_eval.json
```

### 3. Zero-shot lesion localization

```bash
python localize.py \
  --manifest path/to/mask_manifest.csv \
  --checkpoint runs/colpomil_seed42/best_model.pt \
  --out_json runs/colpomil_seed42/localization_eval.json
```

---

## Data & weights

- **Public benchmarks**:
  - **AnnoCerv** (European multi-stain cohort & lesion masks): [github.com/iclx/AnnoCerv](https://github.com/iclx/AnnoCerv)
  - **Intel & MobileODT Cervical Cancer Screening**: [kaggle.com/c/intel-mobileodt-cervical-cancer-screening](https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening)
- **Foundation encoder**: `vit_large_patch16_dinov3.lvd1689m` loaded via `timm` from its official pretrained release.
- **Colpo4K clinical cohort**: Not publicly redistributed under institutional patient privacy regulations; de-identified data may be requested from the corresponding authors subject to ethics approval.
- **Trained ColpoMIL checkpoints**: Available to qualified researchers on reasonable request.

---

## Repository layout

```text
ColpoMIL/
├── assets/
│   ├── figure_1.png               # Study overview & benchmark summary
│   └── figure_2.png               # Architecture & physiological readout
├── colpomil/
│   ├── model.py                   # ColpoMIL (Eqs. 1–7) and MatchedABMIL comparator
│   ├── losses.py                  # Dual categorical–ordinal loss and probability fusion
│   ├── dataset.py                 # Examination bag loader and stochastic stain dropout
│   ├── fusion.py                  # Platt scaling, multimodal logistic fusion, and DCA
│   ├── metrics.py                 # 4-grade metrics, DeLong test, ECE, Brier, bootstrap CI
│   └── utils.py                   # EMA, LLRD optimizer grouping, and 5-view ms5 TTA
├── configs/
│   └── colpomil_default.yaml      # Default training & inference hyperparameters
├── train.py                       # Train ColpoMIL or MatchedABMIL
├── evaluate.py                    # Calibration, multimodal triage, DCA, and stress tests
├── localize.py                    # Zero-shot within-frame Top-16 lesion localization
├── requirements.txt
└── LICENSE
```

## License

Released under the [MIT License](LICENSE).
