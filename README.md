# Predicting Pharmacy Delivery  Feedback Using Machine Learning

## 1. Project Overview

This project builds an advanced machine learning pipeline to predict **customer feedback type** (Negative / Neutral / Positive) for pharmacy delivery orders. The pipeline covers end-to-end ML: feature engineering, mutual information analysis, hyperparameter-tuned classification, stacking ensemble, and comprehensive evaluation including ROC-AUC, log loss, permutation importance, and learning curves.

## 2. Problem Statement

Task: Multi-class classification  
Target variable: `Customer Feedback Type` → {Negative, Neutral, Positive}  
Business relevance: Identifying the drivers of negative pharmacy customer feedback allows delivery platforms to proactively intervene — improving order accuracy, delivery speed, or pricing strategy before a customer churns.

> Why classification, not regression?  
> The target is a discrete category label, not a continuous number. Regression (e.g., Linear Regression) is inappropriate here. All models selected are classifiers.

## 3. Dataset

| Property | Value |
| Source | Fast Delivery Agent Reviews (internal dataset) |
| Total records | ~5,000+ (all order types) |
| Pharmacy subset | **993 records** |
| Features | 12 original + 4 engineered = **13 final features** |
| Target classes | Negative (338), Neutral (333), Positive (322) — **balanced** |
| Missing values | None |

Original columns used:
- `Delivery Time (min)` — continuous
- `Customer Service Rating` — ordinal (1–5)
- `Order Accuracy` — binary (Correct / Incorrect)
- `Price Range` — categorical (Low / Medium / High)
- `Discount Applied` — binary (Yes / No)
- `Product Availability` — binary (In Stock / Out of Stock)
- `Agent Name` — categorical (4 platforms)
- `Location` — categorical (10 Indian cities)
- `Rating` — continuous (1.0–5.0)

## 4. Project Structure

pharmacy_ml_project/
│
├── ml_pharmacy_advanced.py          # Main ML pipeline (run this)
├── Fast_Delivery_Agent_Reviews_csv.csv  # Dataset
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
└── advanced_model_analysis.png      # Generated after running (output)

## 5. Installation & Setup

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Step 1: Clone or download this project folder

cd pharmacy_ml_project

### Step 2: (Recommended) Create a virtual environment

# Create virtual environment
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — macOS/Linux
source venv/bin/activate

### Step 3: Install dependencies

pip install -r requirements.txt

## 6. How to Run

Make sure the dataset CSV is in the same folder as the script, then run:

python ml_pharmacy_advanced.py

Expected runtime: 3–8 minutes (RandomizedSearchCV with 30 iterations + learning curves)

Output: Console logs with all metrics + `advanced_model_analysis.png` saved in the same directory.

## 7. Pipeline Overview

Raw CSV
  │
  ▼
Filter: Order Type == "Pharmacy"
  │
  ▼
Feature Engineering
  ├── Encode categoricals (LabelEncoder)
  ├── Service_Quality     = 0.6×ServiceRating + 0.4×OrderAccuracy
  ├── Delivery_Bucket     = cut(DeliveryTime → slow/medium/fast)
  ├── Value_Perception    = Discount×2 + (2 - PriceRange)
  └── Fulfillment_Score   = ProductAvailability + OrderAccuracy
  │
  ▼
Mutual Information Analysis             (feature relevance ranking)
  │
  ▼
Train/Test Split: 80% / 20%  (stratified, random_state=42)
  │
  ▼
StandardScaler (fit on train only → transform test)
  │
  ├── Model A: Gradient Boosting (RandomizedSearchCV, n_iter=30)
  ├── Model B: SVM RBF (GridSearchCV)
  └── Model C: Stacking Ensemble (GBM + SVM → LogisticRegression)
  │
  ▼
Evaluation
  ├── Test Accuracy, Weighted F1, Log Loss
  ├── 5-Fold Cross-Validation (F1 mean ± std)
  ├── Classification Report (per-class precision/recall/F1)
  ├── Confusion Matrices (all 3 models)
  ├── Multiclass ROC Curves (One-vs-Rest, AUC per class)
  ├── Permutation Importance (GBM, n_repeats=20)
  └── Learning Curves (GBM + SVM)

## 8. Models Used

### Model A — Gradient Boosting Classifier
- Why: Sequential ensemble that minimizes loss directly at each step; stronger than Random Forest on tabular data with weak features
- Tuning: `RandomizedSearchCV` (n_iter=30) over: `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_split`, `max_features`
- CV strategy: `StratifiedKFold(5)` — preserves class balance in each fold
- Does not require scaling

### Model B — Support Vector Machine (RBF kernel)
- Why: Maximises the margin between classes in high-dimensional space; effective with small-to-medium datasets
- Tuning: `GridSearchCV` over: `C`, `kernel` (rbf/poly), `gamma`
- Requires `StandardScaler` — fit on training data only to prevent data leakage
- `probability=True` enables predict_proba for ROC-AUC and log loss

### Model C — Stacking Ensemble
- Why: Combines complementary error patterns of GBM (tree-based) and SVM (margin-based); meta-learner learns when to trust each base model
- Architecture: GBM + SVM as base learners → Logistic Regression meta-learner
- CV=5 for generating out-of-fold predictions for the meta-learner

## 9. Evaluation Metrics

| Metric | Why used |
| Weighted F1 | Primary metric — balances precision & recall; appropriate for 3-class problems |
| Test Accuracy | Intuitive baseline; valid here since classes are balanced |
| Log Loss | Penalises confident wrong predictions; measures probability calibration |
| ROC-AUC (OvR) | Measures discriminative power per class regardless of threshold |
| CV F1 mean ± std | Measures model stability; low std = reliable generalisation |
| Permutation Importance | Model-agnostic feature importance; unbiased vs GBM's built-in |
| Learning Curves | Diagnoses underfitting vs overfitting; guides next steps |

## 10. Results Summary

| Model | Test Acc | Weighted F1 | Log Loss | CV F1 |
|---|---|---|---|---|
| GBM (RandomizedCV) | ~0.43 | ~0.43 | ~1.29 | ~0.37 ± 0.03 |
| SVM (GridSearchCV) | ~0.34 | ~0.34 | ~1.10 | ~0.34 ± 0.02 |
| Stacking Ensemble | ~0.28 | ~0.24 | ~1.10 | ~varies |

> ✔ Recommended model: GBM — highest weighted F1 and test accuracy.  
> Note: Exact values will vary slightly due to randomised search; results above are representative.

## 11. Key Findings & Discussion

### Why is accuracy near 33–43%?
Random chance for 3 balanced classes = 33.3%. GBM achieves ~43%, indicating it captures some signal. However, Mutual Information analysis reveals that **all structured features have near-zero MI with the target**, meaning:

1. The dataset's `Review Text` column (unused here) likely contains the primary sentiment signal — this is a **Natural Language Processing (NLP) task
2. Location and Agent Name carry the highest MI scores, suggesting feedback is more correlated with *which city/platform* than operational metrics like delivery time

### What this means for your paper Discussion section:
The low predictive accuracy across all models is consistent with near-zero mutual information between structured delivery features and customer sentiment labels. The 'Review Text' column, currently excluded from this analysis, likely encodes the dominant signal. Future work should incorporate NLP-based feature extraction — such as TF-IDF bag-of-words or sentence transformer embeddings — to substantially improve predictive performance. The finding that geographic location (city) and delivery platform are the strongest predictors suggests that macro-level service quality differences between platforms and regions drive sentiment more than individual order-level metrics.

### Stacking underperforms — why?
With very noisy base learners (~34% each), the meta-learner has insufficient signal to learn a useful combination. Stacking yields the best gains when base models are already accurate and diverse.

### Learning curves interpretation:
- If train F1 >> val F1: overfitting → increase regularisation (higher `min_samples_split`, lower `max_depth`)
- If both train and val F1 are low and converge: underfitting / weak features → better features needed (NLP)

## 12. Output Files

| File | Description |
| `advanced_model_analysis.png` | 10-panel figure: model comparison, confusion matrices, ROC curves, permutation importance, learning curves, MI ranking.