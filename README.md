# disease-prediction
Predicting breast cancer (malignant or benign) from patient measurements.
- Dataset: Breast Cancer Wisconsin, 569 patients, 30 features.

DAY 1: Loaded and Explored the Data.
- no missing values
- 357 benign, 212 malignant(classes are imbalanced)

Next: Train and Compare Machine Learning Models.

Day 2: First model
- Stratified 80/20 train-test split
- Scaled features, then trained logistic regression
- Test accuracy: 98.2%
- Malignant recall: 97.6% (41 of 42 caught)

Next: Compare models using cross-validation.

*A learning project, not a diagnostic tool.*

Day 3: Model comparison (5-fold cross-validation)

| Model | Accuracy | Malignant recall |
|---|---|---|
| Logistic regression | 97.8% | 96.5% |
| Random forest | 96.3% | 95.9% |

Day 4: What the model uses
![Top 10 features](feature_importance.png)
![Confusion matrix](confusion_matrix.png)

