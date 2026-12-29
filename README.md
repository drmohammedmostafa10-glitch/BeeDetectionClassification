# BeeHealth-XAI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25762996.svg)](https://doi.org/10.5281/zenodo.25762996)

**Explainable and imbalance-aware honey bee health classification for precision apiculture**

This repository contains the code and the extracted feature matrix for the study
*BeeHealth-XAI: Explainable and imbalance-aware honey bee health classification for precision apiculture*
by Mohammed M. Ahmed (Faculty of Computing and Information Technology, Sohar University, Sohar, Oman;
Faculty of Computers and Artificial Intelligence, University of Sadat City, Sadat City, Egypt).

Single-bee images are described by 561 hand-crafted colour, shape and texture descriptors. The class imbalance
is handled by resampling (six strategies are compared), a compact feature subset is selected, and six
classifiers are evaluated. The decisions are explained with exact TreeSHAP attributions and permutation importance.

## Pipeline

1. Images from the BeeImage dataset (5,172 crops, 6 health categories)
2. Resizing to 64 × 64 pixels (Lanczos)
3. 561 descriptors: RGB/HSV histograms, channel moments, HOG, uniform LBP, Hu moments, Sobel edge statistics
4. Standardisation and stratified 80/20 split (seed 42)
5. Class balancing: SMOTE, ADASYN, Borderline-SMOTE, SMOTE-Tomek, SMOTE-ENN, SMOTE-NC (selected: SMOTE-ENN)
6. Feature selection: variance, mutual information, ANOVA F, random-forest importance, extra-trees (selected: RF importance, 141 features)
7. Classifiers: random forest, extra trees, gradient boosting, RBF-SVM, k-NN (k = 7), decision tree
8. Evaluation (accuracy, balanced accuracy, macro-F1, G-mean, MCC, κ, ROC-AUC, AP, bootstrap CIs, McNemar tests) and explanation (TreeSHAP, permutation importance)

## Results (hold-out set, 1,035 images)

| Classifier | Accuracy | Balanced acc. | Macro-F1 | G-mean | MCC |
|---|---|---|---|---|---|
| Random forest | 0.9739 | 0.9593 | 0.9604 | 0.9765 | 0.952 |
| Extra trees | 0.9749 | 0.9622 | 0.9622 | 0.9782 | 0.954 |
| Gradient boosting | 0.9565 | 0.9239 | 0.9277 | 0.9568 | 0.921 |
| **SVM (RBF)** | 0.9729 | **0.9660** | 0.9608 | **0.9802** | 0.950 |
| k-NN (k = 7) | 0.9333 | 0.9419 | 0.9123 | 0.9645 | 0.883 |
| Decision tree | 0.9227 | 0.8796 | 0.8794 | 0.9295 | 0.860 |

The RBF-SVM is the final model because it attains the highest balanced accuracy and G-mean. TreeSHAP assigns
87% of the attribution to colour descriptors, and jointly permuting the colour features reduces balanced
accuracy to near chance level. All runs are deterministic (seed 42), and the analysis scripts assert that the
re-created models reproduce the values above.

**Evaluation protocol.** The partition is stratified at image level. The crops come from 45 videos, so crops
of the same recording can appear in both the training and the test set. The results therefore describe
performance on recordings represented in the training data; leave-video-out evaluation is discussed in the paper.

## Repository structure

```
bee_health_pipeline.py        Steps 1-7: features, resampling and feature-selection comparison, classifiers,
                              auxiliary pollen tasks -> outputs/pipeline/
analysis/
  extended_evaluation.py      MCC, kappa, ROC/PR, bootstrap CIs, McNemar tests, timing, t-SNE, figures
  make_figures.py             Result figures of the paper and its supplementary material
  shap_analysis.py            TreeSHAP (extra trees), permutation importance (SVM), XAI figures
  xai_varroa_check.py         Checks behind the statements on the two Varroa categories
data/
  extracted_features.csv      561 descriptors + labels for all 5,172 images
requirements.txt
```

All outputs are written to `outputs/`.

## Installation

Python 3.12 was used.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python bee_health_pipeline.py          # uses data/extracted_features.csv, no images needed
python analysis/extended_evaluation.py
python analysis/make_figures.py
python analysis/shap_analysis.py
python analysis/xai_varroa_check.py
```

The figures that show example images (dataset samples, descriptor illustration, local SHAP explanations) and
re-extracting the descriptors require the original images. Download the BeeImage dataset from
[Kaggle](https://www.kaggle.com/datasets/jenny18/honey-bee-annotated-images) and place it as

```
data/bee_data.csv
data/bee_imgs/bee_imgs/*.png
```

or point the environment variable `BEE_IMG_DIR` to the image folder. If `data/extracted_features.csv` is
deleted, `bee_health_pipeline.py` extracts the descriptors again from the images.

## Notes on the feature file

* `file`, `health`, `pollen_carrying` and the `*_encoded` columns are the labels; all other columns are descriptors.
* The colour histograms are computed on the OpenCV BGR array, so `hist_rgb_R/G/B` hold the blue, green and red
  channels, respectively. The names are kept for compatibility.
* The 8-bit OpenCV hue channel spans 0-179, so `hist_hsv_H_23` ... `hist_hsv_H_31` are always zero.

## Data

The BeeImage dataset was created by Jenny Yang and is available on
[Kaggle](https://www.kaggle.com/datasets/jenny18/honey-bee-annotated-images); please refer to its page for the
dataset licence and cite it when using the data.

## Citation

If you use this code or the feature matrix, please cite the archived software:

> Ahmed, M. M. (2026). *BeeHealth-XAI: Explainable and imbalance-aware honey bee health classification for precision apiculture* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25762997

The DOI [10.5281/zenodo.25762996](https://doi.org/10.5281/zenodo.25762996) always resolves to the latest version. The reference of the accompanying paper will be added once it is published.

## License

The code is released under the MIT License (see `LICENSE`).
