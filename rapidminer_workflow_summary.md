# Archived coursework workflow inventory

The original RapidMiner project included the following 15 workflow definitions, all configured for 10-fold cross-validation. This inventory documents their design; it does not claim that these workflows were executed again or that their performance results were verified in this portfolio update.

| Learner | Baseline | Feature selection | SMOTE |
|---|---|---|---|
| Decision tree (gain ratio) | Yes | Top 10 information gain | Training fold |
| Random forest (100 trees, gain ratio) | Yes | Top 10 information gain | Training fold |
| Naive Bayes | Yes | Top 10 information gain | Training fold |
| Logistic regression (H2O operator) | Yes | Top 10 information gain ratio | Training fold |
| k-NN (k=5, weighted vote) | Yes | Top 10 information gain | Training fold |

**Shared pipeline:** repository retrieval → assign diagnosis label / ID special role → attribute selection → Z-transformation → experiment variant → 10-fold cross-validation → apply model → binomial performance. Baseline also includes an attribute-missingness filter. The SMOTE operator is in the training subprocess, with five neighbours and class equalization configured. The feature-selection variant computes weights before cross-validation. Sampling is set to automatic, and local random seed is disabled. RapidMiner performance is not re-created by merely opening a process definition.

## Evaluation audit

- Moving fitted normalization, filtering and supervised feature selection into each training fold is important to avoid leakage. Apply training-fitted transformations to the validation fold.
- Keep synthetic sampling in the training fold; do not score synthetically generated examples as test data.
- Explicitly designate the malignant class before counting malignant false negatives.
- Use a separate untouched test set after model selection, with a stratified split and reproducible settings.

The accompanying Python evaluation is an independent, explicitly qualified extension of this design. It does not import the archived dataset, reproduce H2O or RapidMiner classifiers exactly, or assert the earlier numeric results.
