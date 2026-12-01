<div align="center">

# BGCA-Fusion

### Bidirectional Gated Cross-Attention for Multimodal Breast Cancer Diagnosis from Mammograms and Clinical Reports

[![Journal](https://img.shields.io/badge/Advanced_Intelligent_Systems-Wiley-0A3D62)](https://onlinelibrary.wiley.com/journal/26404567)
[![DOI](https://img.shields.io/badge/DOI-10.1002%2Faisy.70680-1F6FEB)](https://doi.org/10.1002/aisy.70680)
[![Demo](https://img.shields.io/badge/Demo-Video-E34F26)](https://drive.google.com/file/d/1M--muw6qmSiA6Tb9DdVYg3ar6Ci546kz/view?usp=sharing)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

**Progga Parmita Roy**<sup>1,5,†</sup> · **Fahim Shahriar**<sup>2,5,†</sup> · **Mrittika Roy**<sup>3,5,†</sup> · **Mohammad Junayed Hasan**<sup>4,5,6</sup> · **M. R. C. Mahdy**<sup>4,5,*</sup>

<sup>1</sup>Department of Computer Science, American International University-Bangladesh, Dhaka, Bangladesh<br>
<sup>2</sup>Department of Building Engineering and Construction Management, Khulna University of Engineering & Technology, Khulna, Bangladesh<br>
<sup>3</sup>Department of Computer Science & Engineering, Rajshahi University of Engineering & Technology, Rajshahi, Bangladesh<br>
<sup>4</sup>Department of Electrical and Computer Engineering, North South University, Dhaka, Bangladesh<br>
<sup>5</sup>Mahdy Research Academy, Dhaka, Bangladesh<br>
<sup>6</sup>NSU Center of Quantum Computing, North South University, Dhaka, Bangladesh

<sup>†</sup>Equal contribution &nbsp;&nbsp; <sup>*</sup>Corresponding author

*Advanced Intelligent Systems* (Wiley), 2026 · Article ID: AISY70680 · DOI: [10.1002/aisy.70680](https://doi.org/10.1002/aisy.70680)

</div>

---

<p align="center">
  <img src="assets/artwork.jpeg" alt="BGCA-Fusion graphical abstract" width="820">
</p>

## Contents

- [Abstract](#abstract)
- [Highlights](#highlights)
- [Motivation](#motivation)
- [Method](#method)
- [Results](#results)
- [Interactive Demo](#interactive-demo)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Datasets](#datasets)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Citation](#citation)
- [License](#license)

## Abstract

Current computer-aided diagnosis systems for breast cancer typically rely on unimodal analysis of mammographic images or clinical reports, failing to capture the complementary information that radiologists integrate during assessment. This limitation yields suboptimal sensitivity to malignancies and reduced reliability. To address this gap, we introduce **BGCA-Fusion**, a multimodal deep-learning framework that integrates mammographic images and clinical text through a **Bidirectional Gated Cross-Attention (BGCA)** mechanism. The BGCA module performs adaptive bidirectional attention-based fusion of independently extracted visual and textual features through learnable gates that balance modality contributions by diagnostic relevance. Visual features are extracted using an ensemble of convolutional and transformer networks, while clinical metadata is converted into natural language sentences processed by domain-specific BERT models. Evaluation on three public mammography datasets (DMID, INbreast, MIAS) shows that BGCA-Fusion attains a mean macro F1-score of **94.54%** and AUC of **98.90%** on the combined distribution, substantially outperforming unimodal baselines. Cross-modal ablations confirm that bidirectional attention prevents modality dominance while preserving clinically meaningful interactions. These findings suggest that integrating routinely collected clinical metadata with imaging data through attention-based fusion can enhance diagnostic accuracy in breast cancer screening and may reduce false negatives in population-level mammography programs.

## Highlights

- **Bidirectional Gated Cross-Attention.** Text tokens attend over image tokens and image tokens attend over text tokens, with learnable sigmoid gates that balance each modality's own features against the attended cross-modal context.
- **Feature-level vision ensemble.** Spatial tokens from the best CNN (DenseNet121 or ResNet152) are combined with DeiT tokens, capturing both local texture and global structure.
- **Clinical text pipeline.** Structured metadata and radiologist reports are converted into coherent natural-language sentences, with label-indicative terms removed, for domain-specific BERT encoders.
- **Rigorous evaluation.** Ten random seeds with bootstrap confidence intervals, zero-shot cross-dataset generalization, semi-supervised domain adaptation, label permutation testing, and cross-modal shuffling.

## Motivation

<p align="center">
  <img src="assets/motivation.png" alt="Motivation for BGCA-Fusion" width="900">
</p>

<p align="center"><sub><b>Figure 1.</b> (A) Unimodal methods that rely only on mammograms or only on clinical reports miss part of the patient picture. (B) These diagnostic blind spots increase uncertainty and reduce performance. (C) BGCA-Fusion integrates both modalities through bidirectional gated cross-attention.</sub></p>

## Method

<p align="center">
  <a href="assets/Final_architecture.png"><img src="assets/architecture.png" alt="BGCA-Fusion system architecture" width="960"></a>
</p>

<p align="center"><sub><b>Figure 2.</b> Overall pipeline: preprocessing, unimodal encoder selection, frozen feature extraction, feature-level vision ensemble, Bidirectional Gated Cross-Attention, and classification. Click the figure for the full-resolution version.</sub></p>

The pipeline has four stages:

1. **Unimodal encoders.** CNNs (DenseNet121, ResNet50/152, EfficientNet-B0/B1), vision transformers (DeiT, EfficientViT-B0) and BERT variants (BERT, BioBERT, BioClinicalBERT, MedBERT) are fine-tuned separately. The best encoders for each dataset are then frozen and used as feature extractors.
2. **Feature-level vision ensemble.** The final CNN feature map is flattened into spatial tokens, projected to the ViT width, tagged with a learnable source embedding, and concatenated with the DeiT tokens to form a single vision token sequence.
3. **BGCA fusion.** In each direction, query tokens of one modality attend over the tokens of the other, and a sigmoid gate mixes the result with the query's own projected features:

$$
\alpha_{t \to v} = \mathrm{softmax}\left(\frac{\mathbf{Q}_t\mathbf{K}_v^\top}{\sqrt{d_k}}\right), \qquad
\mathbf{a}_{t \to v} = \alpha_{t \to v}\mathbf{V}_v
$$

$$
\mathbf{z}_{t \to v} = \sigma\left(\mathbf{W}_g[\mathbf{x}_t ; \mathbf{a}_{t \to v}]\right), \qquad
\mathbf{y}_{t \to v} = \mathbf{z}_{t \to v} \odot \mathbf{W}_{q'}\mathbf{x}_t + (1 - \mathbf{z}_{t \to v}) \odot \mathbf{a}_{t \to v}
$$

The vision-to-text direction is symmetric, with report padding masked out of the attention.

4. **Classification.** The enhanced text [CLS] token and a summary of the enhanced vision tokens are concatenated into a 1024-dimensional fused vector and classified by a fully connected head (512 → 256 → 2).

## Results

All values are mean ± standard deviation (%) over ten random seeds. The best BGCA-Fusion variant for each dataset is shown.

| Dataset | Encoders | Accuracy | Precision | Recall | Macro F1 | AUC | Best unimodal F1 |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| DMID | ResNet152 + DeiT + BioBERT | 96.36 ± 1.60 | 94.54 ± 2.11 | 96.41 ± 2.42 | **95.38 ± 2.10** | **99.39 ± 0.61** | 89.38 (MedBERT) |
| INbreast | ResNet152 + DeiT + BioClinicalBERT | 95.74 ± 3.64 | 94.01 ± 5.22 | 96.70 ± 2.63 | **94.97 ± 4.43** | **99.13 ± 0.15** | 91.27 (BioBERT) |
| MIAS | DenseNet121 + DeiT + BERT | 92.96 ± 1.43 | 93.16 ± 1.41 | 92.97 ± 1.45 | **92.95 ± 1.44** | **98.89 ± 0.65** | 90.51 (DeiT) |
| Combined | DenseNet121 + DeiT + BERT | 96.03 ± 2.15 | 94.02 ± 3.31 | 95.13 ± 2.71 | **94.54 ± 2.96** | **98.90 ± 1.06** | 86.12 (BioBERT) |

<details>
<summary><b>Fusion ablation on the Combined dataset</b></summary>
<br>

| Fusion strategy | Macro F1 | AUC |
|:--|:-:|:-:|
| Frozen late fusion (concatenation) | 93.16 ± 2.06 | 98.93 ± 0.57 |
| Bidirectional cross-attention without gating | 94.36 ± 2.87 | 98.61 ± 1.30 |
| BGCA with partially unfrozen encoders | 80.29 ± 2.64 | 91.91 ± 2.11 |
| **BGCA-Fusion (frozen encoders)** | **94.54 ± 2.96** | **98.90 ± 1.06** |

</details>

<details>
<summary><b>Cross-dataset generalization and semi-supervised domain adaptation</b></summary>
<br>

| Setting | Train | Test | Macro F1 | AUC |
|:--|:--|:--|:-:|:-:|
| Zero-shot | INbreast + MIAS | DMID | 79.01 ± 1.41 | 90.67 ± 2.02 |
| Zero-shot | DMID + MIAS | INbreast | 69.38 ± 3.89 | 74.40 ± 1.25 |
| Zero-shot | DMID + INbreast | MIAS | 75.56 ± 0.43 | 90.79 ± 0.45 |
| SSDA | INbreast + MIAS + 10% DMID | 90% DMID | 85.88 ± 1.77 | 95.57 ± 0.42 |
| SSDA | DMID + INbreast + 10% MIAS | 90% MIAS | 77.39 ± 1.71 | 91.80 ± 0.81 |

</details>

Full results, confidence intervals, statistical tests and explainability analyses are reported in the paper.

## Interactive Demo

A Streamlit application runs the trained Combined-dataset model (DenseNet121 + DeiT + BERT) on a mammogram and its clinical report. It returns the prediction with class probabilities, an estimate of how much the report and the mammogram each contributed to the decision, and a fused-output Grad-CAM showing the image regions that support malignancy.

<p align="center">
  <a href="https://drive.google.com/file/d/1M--muw6qmSiA6Tb9DdVYg3ar6Ci546kz/view?usp=sharing">
    <img src="assets/app-interface.png" alt="BGCA-Fusion demo application. Click to watch the demo video." width="900">
  </a>
</p>

<p align="center"><b>▶ <a href="https://drive.google.com/file/d/1M--muw6qmSiA6Tb9DdVYg3ar6Ci546kz/view?usp=sharing">Watch the demo video</a></b></p>

**Run the demo locally**

1. Install the dependencies (see [Installation](#installation)).
2. Place the trained fused checkpoint at `final-model/combined-fused-model/best_model_seed_314.bin`. Trained checkpoints are not included in this repository because of their size.
3. From the repository root, run:

```bash
streamlit run app/streamlit_app.py
```

The app uses a CUDA GPU when one is available and falls back to the CPU otherwise. A GPU with 8 GB of memory is sufficient.

> [!IMPORTANT]
> The demo is intended for research purposes only. It is not a medical device and must not be used for clinical diagnosis.

## Repository Structure

```
bgca-multimodal/
├── DMID/                      # DMID experiments
│   ├── Vision_model_dmid/         # CNN / ViT training
│   ├── Text_model_dmid/           # BERT-family training and sentence generation
│   └── Multimodal_model_dmid/     # BGCA-Fusion
├── INbreast/                  # INbreast experiments (same layout)
├── MIAS/                      # MIAS experiments (vision + multimodal)
├── Combined/                  # Combined DMID + INbreast + MIAS (vision + multimodal)
├── app/                       # Streamlit demo
│   ├── streamlit_app.py
│   └── inference.py
├── assets/                    # Figures used in this README
├── requirements.txt
└── LICENSE
```

Each `Multimodal_model_*` directory contains the BGCA block (`gated_cross_attention.py`), the full model (`multimodal_model.py`), the classification head, model loaders, a configuration file and a notebook that runs the multi-seed experiments.

## Installation

The experiments were run with Python 3.11, PyTorch 2.5 and CUDA 12.1.

```bash
git clone https://github.com/FahimS45/bgca-multimodal.git
cd bgca-multimodal

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the CUDA build of PyTorch first, choosing the command for your system from https://pytorch.org
pip install -r requirements.txt
```

`transformers` must be below version 5. Pretrained encoders are downloaded from the Hugging Face Hub on first use: `bert-base-uncased`, `dmis-lab/biobert-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `Charangan/MedBERT` and `facebook/deit-base-distilled-patch16-224`.

## Datasets

The datasets are publicly available but are not redistributed here. Please obtain them from their providers and follow their terms of use.

| Dataset | Images used | Malignant / Non-malignant | Text source | Access |
|:--|:-:|:-:|:--|:--|
| DMID | 510 | 130 / 380 | Report metadata and breast composition, converted to sentences | [Figshare](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883) |
| INbreast | 308 | 100 / 208 | Radiologist reports, translated from Portuguese and filtered | Moreira et al., *Academic Radiology*, 2012 |
| MIAS | 322 | 52 / 270 | Structured annotations, converted to sentences | [Kaggle](https://www.kaggle.com/datasets/kmader/mias-mammography) |

Benign and normal cases are merged into a single non-malignant class. For INbreast, BI-RADS 1–2 are labelled non-malignant, BI-RADS 4–6 malignant, and BI-RADS 3 is excluded. Each dataset is split 70/15/15 into training, validation and test sets; INbreast uses a patient-grouped split so that a report never appears in more than one subset.

## Reproducing the Experiments

Experiments follow the same three steps for every dataset. File paths in the configuration files point to the original Kaggle environment and should be updated to your local data and checkpoint locations.

**1. Train the vision encoders**

```bash
cd DMID/Vision_model_dmid          # or INbreast/, MIAS/, Combined/
python vision_main.py              # settings in vision_config.py
```

**2. Train the text encoders**

```bash
cd DMID/Text_model_dmid            # or INbreast/Text_model_inb
python main.py                     # settings in config.py
```

**3. Train BGCA-Fusion with frozen encoders**

```bash
cd Combined/Multimodal_model_combined
python main_script.py              # settings in config_file.py
```

For DMID, INbreast and MIAS, run the notebook in the corresponding `Multimodal_model_*` directory (for example `multimodal_learning_dmid.ipynb`). All multimodal experiments are repeated over ten seeds (42, 77, 7, 101, 314, 2024, 123, 88, 11, 999) and summarized with bootstrap 95% confidence intervals.

## Citation

If you find this work useful, please cite:

```bibtex
@article{roy2026bgcafusion,
  title   = {{BGCA-Fusion}: Bidirectional Gated Cross-Attention for Multimodal Breast Cancer Diagnosis from Mammograms and Clinical Reports},
  author  = {Roy, Progga Parmita and Shahriar, Fahim and Roy, Mrittika and Hasan, Mohammad Junayed and Mahdy, M. R. C.},
  journal = {Advanced Intelligent Systems},
  year    = {2026},
  doi     = {10.1002/aisy.70680}
}
```

## License

This project is released under the [MIT License](LICENSE). The datasets are subject to the licenses and terms of their respective providers.

## Acknowledgments

We thank the creators of the DMID, INbreast and MIAS datasets for making them available to the research community, and the developers of PyTorch, Hugging Face Transformers and Streamlit.
