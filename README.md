# Week 2: Model Comparison and Learning from Mistakes

## Overview

This project compares different machine learning classification models to identify handwritten digits. It uses the Scikit-learn Digits dataset for model comparison and the MNIST dataset to evaluate the selected model on a larger collection of handwritten digits.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Google Colab / Jupyter Notebook

## Models Compared

Four classification algorithms were evaluated using 5-fold cross-validation:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Random Forest

### Cross-Validation Results

| Model | Mean Accuracy |
|---|---:|
| Logistic Regression | 96.03% |
| KNN | 98.68% |
| SVM | 98.82% |
| Random Forest | 97.28% |

**Best Model: SVM (98.82%)**

SVM achieved the highest mean cross-validation accuracy and was selected for final evaluation.

## Feature Scaling

A Pipeline with `StandardScaler` and SVM was tested to check the effect of feature scaling.

- Original SVM accuracy: 98.82%
- Scaled SVM accuracy: 98.33%

In this experiment, scaling slightly reduced the cross-validation score, so the original SVM model was selected.

## Final Evaluation

The selected SVM model was evaluated on the held-out test set.

**Test Accuracy: 99.17%**

A confusion matrix was generated to visualize the classification results.

### Confusion Matrix and Misclassified Digits

The confusion matrix shows that the model made three incorrect predictions:

- Digit 8 was misclassified as 1 (2 times).
- Digit 9 was misclassified as 7 (1 time).

These errors may be due to similarities in handwriting styles, unclear shapes, or variations in how people write digits.

## MNIST Dataset

The selected SVM model was also trained and evaluated using a 10,000-image subset of the MNIST dataset.

### Data Preparation

- Loaded MNIST using `fetch_openml('mnist_784', as_frame=False)`.
- Normalized pixel values by dividing them by 255.
- Used 8,000 images for training and 2,000 images for testing.

### MNIST Result

**Test Accuracy: 95.70%**

The model exceeded the assignment's target of 93% accuracy.

## Saved Model

The trained MNIST model was saved using Joblib as:

`digit_model.joblib`

This allows the model to be loaded and reused without training it again.

Example:

```python
import joblib

model = joblib.load("digit_model.joblib")

predictions = model.predict(X_test[:5])

print("Predictions:", predictions)
```

The input should contain normalized MNIST images with 784 features per image.