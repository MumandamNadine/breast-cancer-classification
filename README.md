# Breast Cancer Classification | RapidMiner & Python

**Ntsang Nadine Mumandam Che** | Erasmus Mundus MSc, Smart Cities and Communities

What interests me about data science is not simply achieving a high accuracy score, but understanding what a model's mistakes mean. During a team Data Mining coursework project, we explored breast cancer classification in RapidMiner. This portfolio edition documents the original workflow design and extends the idea through a separate, reproducible Python benchmark, with explicit attention to false negatives and evaluation quality.

## Independent Python benchmark — results

The new benchmark uses scikit-learn's bundled public Wisconsin Diagnostic Breast Cancer dataset: 569 examples, 30 numerical measurements, 212 malignant and 357 benign. The malignant class is explicitly positive. A stratified 80/20 split separates development (455) and held-out evaluation (114). Model selection uses ten shuffled stratified folds on development data only. Standardization, feature selection and synthetic oversampling are fitted or performed exclusively on training folds.

| Model (all features) | Mean CV ROC AUC | Mean CV accuracy | Mean CV malignant recall |
|---|---:|---:|---:|
| Logistic regression | 0.9952 | 97.58% | 95.88% |
| Random forest | 0.9901 | 96.26% | 93.53% |
| K-nearest neighbors | 0.9874 | 96.25% | 90.59% |
| Gaussian naive Bayes | 0.9859 | 93.61% | 90.00% |
| Decision tree | 0.9275 | 93.18% | 89.41% |
| Majority baseline | 0.5000 | 62.63% | 0.00% |

Each of the five classifiers is also evaluated with a top-ten mutual-information feature subset and a training-fold-only numeric SMOTE-style oversampling variant. `cv_metrics.csv` includes all 16 configurations, fold mean and standard deviation, and pooled out-of-fold confusion counts. These settings are analogous to, but not exact implementations of, RapidMiner operators. The predeclared selection rule is highest mean development-fold ROC AUC, with malignant recall as a tie-breaker. Logistic regression with all features was selected.

![Development cross-validation comparison](cv_comparison.png)

### Held-out test (selected model only)

| Metric | Value |
|---|---:|
| ROC AUC | 0.9960 |
| Accuracy | 96.49% (110/114) |
| Malignant recall | 92.86% (39/42) |
| Malignant precision | 97.50% |
| Specificity | 98.61% (71/72) |
| False negatives | 3 |
| False positives | 1 |

![Held-out confusion matrix](holdout_confusion_matrix.png)

Three malignant examples were classified as benign. This is precisely why accuracy is insufficient in a health-related classification study. The small test set and a single split do not establish clinical utility or generalizability.

## Original RapidMiner coursework and the follow-up

The supplied original RapidMiner 12.0.005 workflow definitions implement five classifiers across three experiment variants: baseline, top-ten information-based feature selection and SMOTE oversampling. They configure 10-fold cross-validation and binomial classification performance operators.

- The original workflows assign diagnosis as label and ID as a special role.
- The original normalization is outside cross-validation; supervised top-ten selection is also outside cross-validation in the feature-selection variant. Both may allow validation information to influence preprocessing. SMOTE is inside the training subprocess in the oversampling variant.
- The original binary performance operators do not manually specify a positive class. Without the saved result objects or report, archived accuracy and false-negative counts cannot be verified from `.rmp` definitions alone.
- The Python extension addresses these issues, explicitly designates malignant as positive, compares a majority baseline, fixes random seeds, and evaluates the selected configuration only on a separate holdout.

See `rapidminer_workflow_summary.md` for a configuration inventory. This independent extension is not a direct rerun of RapidMiner and does not replace the original coursework results. It was prepared with AI assistance; the original project was team coursework.

## Reproduce the independent evaluation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest test_evaluate
python evaluate.py
```

The script reads the dataset bundled with scikit-learn and writes aggregate CV and holdout metrics and charts to the repository directory. No row-level records, specimen IDs, predictions, or fitted models are committed. The two synthetic unit tests check oversampling counts and malignant false-negative interpretation.

**Source:** Wisconsin Diagnostic Breast Cancer (WDBC), W. H. Wolberg, W. N. Street, and O. L. Mangasarian, via the UCI Machine Learning Repository and the scikit-learn `load_breast_cancer` loader. [UCI dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). [Scikit-learn dataset loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).

## Limitations and future work

A historical teaching dataset of 569 samples, one holdout split, and internal cross-validation cannot demonstrate reliable performance across populations, institutions, or acquisition settings. The data are derived from digitized fine-needle aspirate images; this is not a screening workflow. The benchmark is educational only, not medical advice, clinical validation, or a tool for diagnosis. Future work would include external validation, uncertainty estimates, calibration and pre-specified threshold evaluation under appropriate clinical expertise. A real SMOTE library could also replace the small educational numeric interpolation routine.
