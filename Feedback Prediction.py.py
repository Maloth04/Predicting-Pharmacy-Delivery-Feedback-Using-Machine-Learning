# Predicting Pharmacy Delivery  Feedback Using Machine Learning
# Pipeline: Feature Engineering → GBM + SVM → Stacking Ensemble
# Metrics: Accuracy, Weighted F1, Log Loss, ROC-AUC, Learning Curves

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import sys
warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    RandomizedSearchCV, GridSearchCV,
    cross_val_score, learning_curve
)
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, roc_auc_score, roc_curve,
    log_loss, f1_score
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

# OUTPUT DIRECTORY
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PLOT_PATH = os.path.join(OUTPUT_DIR, "advanced_model_analysis.png")

# 1. LOAD & FILTER
print("─" * 65)
print("Predicting Pharmacy Delivery Feedback Using Machine Learning")
print("─" * 65)

df = pd.read_csv(r"C:\Users\malot\OneDrive\Desktop\Projects\Predicting Pharmacy Delivery  Feedback Using Machine Learning\Machine laerning Termpaper\Fast Delivery Agent Reviews csv.csv")
pharmacy_df = df[df["Order Type"] == "Pharmacy"].copy().reset_index(drop=True)
print(f"\n[DATA]  Records: {len(pharmacy_df)}  |  Features: {pharmacy_df.shape[1]}")
print(pharmacy_df["Customer Feedback Type"].value_counts().to_string())

# 2. ADVANCED FEATURE ENGINEERING
print("\n[STEP 1] Feature Engineering")

le = LabelEncoder()
for col in ["Order Accuracy", "Price Range", "Discount Applied",
            "Product Availability", "Agent Name", "Location"]:
    pharmacy_df[col + "_enc"] = le.fit_transform(pharmacy_df[col])

pharmacy_df["Service_Quality"]   = (pharmacy_df["Customer Service Rating"] * 0.6 +
                                     pharmacy_df["Order Accuracy_enc"] * 0.4)
pharmacy_df["Delivery_Bucket"]   = pd.cut(pharmacy_df["Delivery Time (min)"],
                                           bins=[0, 20, 40, 60],
                                           labels=[1, 2, 3]).astype(int)
pharmacy_df["Value_Perception"]  = (pharmacy_df["Discount Applied_enc"] * 2 +
                                     (2 - pharmacy_df["Price Range_enc"]))
pharmacy_df["Fulfillment_Score"] = (pharmacy_df["Product Availability_enc"] +
                                     pharmacy_df["Order Accuracy_enc"])

features = [
    "Delivery Time (min)", "Customer Service Rating",
    "Order Accuracy_enc", "Price Range_enc",
    "Discount Applied_enc", "Product Availability_enc",
    "Agent Name_enc", "Location_enc", "Rating",
    "Service_Quality", "Delivery_Bucket",
    "Value_Perception", "Fulfillment_Score"
]

le_t = LabelEncoder()
y = le_t.fit_transform(pharmacy_df["Customer Feedback Type"])
class_names = le_t.classes_
X = pharmacy_df[features]

print(f"        Total features: {len(features)}")
print(f"        Classes: {list(class_names)}")

# 3. MUTUAL INFORMATION — FEATURE RELEVANCE
print("\n[STEP 2] Mutual Information Analysis...")
mi = mutual_info_classif(X, y, discrete_features='auto', random_state=42)
mi_df = pd.DataFrame({"Feature": features, "MI": mi}).sort_values("MI", ascending=False)
print(mi_df.to_string(index=False))

# 4. TRAIN-TEST SPLIT & SCALING
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler()
X_tr_sc = sc.fit_transform(X_tr)
X_te_sc = sc.transform(X_te)

print(f"\n[STEP 3] Split → Train: {len(X_tr)}  |  Test: {len(X_te)}")

# 5. MODEL A — GRADIENT BOOSTING
print("\n" + "─" * 65)
print("[MODEL A] Gradient Boosting — RandomizedSearchCV (n_iter=30)")
print("─" * 65)

gbm_params = {
    "n_estimators":      [100, 200, 300],
    "learning_rate":     [0.05, 0.1, 0.2],
    "max_depth":         [3, 4, 5],
    "subsample":         [0.8, 0.9, 1.0],
    "min_samples_split": [2, 5],
    "max_features":      ["sqrt", "log2"]
}
gbm_search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    gbm_params, n_iter=30,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="f1_weighted", n_jobs=-1, random_state=42
)
gbm_search.fit(X_tr, y_tr)
gbm = gbm_search.best_estimator_

y_pred_gbm = gbm.predict(X_te)
y_prob_gbm = gbm.predict_proba(X_te)
acc_gbm = accuracy_score(y_te, y_pred_gbm)
f1_gbm  = f1_score(y_te, y_pred_gbm, average="weighted")
ll_gbm  = log_loss(y_te, y_prob_gbm)
cv_gbm  = cross_val_score(gbm, X, y, cv=5, scoring="f1_weighted")

print(f"  Best params   : {gbm_search.best_params_}")
print(f"  Test Accuracy : {acc_gbm:.4f}")
print(f"  Weighted F1   : {f1_gbm:.4f}")
print(f"  Log Loss      : {ll_gbm:.4f}")
print(f"  CV F1 (5-fold): {cv_gbm.mean():.4f} ± {cv_gbm.std():.4f}")
print("\n" + classification_report(y_te, y_pred_gbm, target_names=class_names))

# 6. MODEL B — SVM
print("\n" + "─" * 65)
print("[MODEL B] SVM — GridSearchCV")
print("─" * 65)

svm_params = {
    "C":      [0.1, 1, 10, 50],
    "kernel": ["rbf", "poly"],
    "gamma":  ["scale", "auto"]
}
svm_grid = GridSearchCV(
    SVC(probability=True, random_state=42),
    svm_params,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="f1_weighted", n_jobs=-1
)
svm_grid.fit(X_tr_sc, y_tr)
svm = svm_grid.best_estimator_

y_pred_svm = svm.predict(X_te_sc)
y_prob_svm = svm.predict_proba(X_te_sc)
acc_svm = accuracy_score(y_te, y_pred_svm)
f1_svm  = f1_score(y_te, y_pred_svm, average="weighted")
ll_svm  = log_loss(y_te, y_prob_svm)
# FIXED: wrap svm in pipeline with scaler to avoid data leakage in cross-val
cv_svm  = cross_val_score(
    Pipeline([("sc", StandardScaler()), ("svm", svm)]),
    X, y, cv=5, scoring="f1_weighted")

print(f"  Best params   : {svm_grid.best_params_}")
print(f"  Test Accuracy : {acc_svm:.4f}")
print(f"  Weighted F1   : {f1_svm:.4f}")
print(f"  Log Loss      : {ll_svm:.4f}")
print(f"  CV F1 (5-fold): {cv_svm.mean():.4f} ± {cv_svm.std():.4f}")
print("\n" + classification_report(y_te, y_pred_svm, target_names=class_names))

# 7. MODEL C — STACKING ENSEMBLE
print("\n" + "─" * 65)
print("[MODEL C] Stacking Ensemble (GBM + SVM → Logistic Regression)")
print("─" * 65)

# FIXED: wrap svm inside a scaler pipeline so stacking receives raw X correctly
svm_pipeline = Pipeline([("sc", StandardScaler()), ("svm", svm)])

stack = StackingClassifier(
    estimators=[
        ("gbm", gbm),
        ("svm", svm_pipeline)
    ],
    final_estimator=LogisticRegression(max_iter=1000, C=1.0),
    cv=5, passthrough=False
)
stack.fit(X_tr, y_tr)
y_pred_st = stack.predict(X_te)
y_prob_st = stack.predict_proba(X_te)
acc_st = accuracy_score(y_te, y_pred_st)
f1_st  = f1_score(y_te, y_pred_st, average="weighted")
ll_st  = log_loss(y_te, y_prob_st)
cv_st  = cross_val_score(stack, X, y, cv=3, scoring="f1_weighted")

print(f"  Test Accuracy : {acc_st:.4f}")
print(f"  Weighted F1   : {f1_st:.4f}")
print(f"  Log Loss      : {ll_st:.4f}")
print(f"  CV F1 (3-fold): {cv_st.mean():.4f} ± {cv_st.std():.4f}")
print("\n" + classification_report(y_te, y_pred_st, target_names=class_names))

# 8. PERMUTATION IMPORTANCE
print("\n[STEP 4] Permutation Importance (GBM)...")
pi = permutation_importance(gbm, X_te, y_te, n_repeats=20,
                             random_state=42, scoring="f1_weighted")
pi_df = pd.DataFrame({
    "Feature": features,
    "Mean": pi.importances_mean,
    "Std":  pi.importances_std
}).sort_values("Mean", ascending=False)
print(pi_df.to_string(index=False))

# 9. VISUALIZATIONS
print("\n[STEP 5] Generating visualizations...")

fig = plt.figure(figsize=(20, 24))
fig.suptitle("Pharmacy Feedback Prediction — Advanced ML Analysis",
             fontsize=17, fontweight="bold", y=0.99)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.35)

models_  = ["GBM", "SVM", "Stacking"]
colors_  = ["#1976D2", "#E64A19", "#388E3C"]
acc_vals = [acc_gbm, acc_svm, acc_st]
f1_vals  = [f1_gbm,  f1_svm,  f1_st]
cv_means = [cv_gbm.mean(), cv_svm.mean(), cv_st.mean()]
cv_stds  = [cv_gbm.std(),  cv_svm.std(),  cv_st.std()]
ll_vals  = [ll_gbm,  ll_svm,  ll_st]

# Plot 1: Model comparison
ax1 = fig.add_subplot(gs[0, :2])
x = np.arange(3); w = 0.25
b1 = ax1.bar(x-w, acc_vals, w, color=colors_, label="Test Accuracy")
b2 = ax1.bar(x,   f1_vals,  w, color=colors_, alpha=0.7, label="Weighted F1")
b3 = ax1.bar(x+w, cv_means, w, color=colors_, alpha=0.4,
             yerr=cv_stds, capsize=5, label="CV F1 (mean±std)")
for b in b1:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
             f"{b.get_height():.3f}", ha="center", fontsize=8.5, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(models_, fontsize=11)
ax1.set_ylim(0, 0.65); ax1.set_ylabel("Score")
ax1.set_title("Model Performance Comparison", fontweight="bold")
ax1.axhline(0.333, ls="--", color="gray", alpha=0.6)
ax1.text(2.6, 0.34, "Random\nBaseline", fontsize=7.5, color="gray")
ax1.legend(fontsize=8)

# Plot 2: Log Loss
ax2 = fig.add_subplot(gs[0, 2])
bars = ax2.bar(models_, ll_vals, color=colors_, edgecolor="white", linewidth=1.2)
for b, v in zip(bars, ll_vals):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
             f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
ax2.axhline(np.log(3), ls="--", color="gray", alpha=0.6)
ax2.text(2.3, np.log(3)+0.02, "Baseline", fontsize=7, color="gray")
ax2.set_ylabel("Log Loss (↓ better)")
ax2.set_title("Log Loss Comparison", fontweight="bold")

# Plots 3-5: Confusion matrices
for ci, (yp, ttl, cmap) in enumerate([
    (y_pred_gbm, "GBM",      "Blues"),
    (y_pred_svm, "SVM",      "Oranges"),
    (y_pred_st,  "Stacking", "Greens")
]):
    ax = fig.add_subplot(gs[1, ci])
    ConfusionMatrixDisplay(confusion_matrix(y_te, yp),
                           display_labels=class_names).plot(
        ax=ax, colorbar=False, cmap=cmap)
    ax.set_title(f"Confusion Matrix — {ttl}", fontweight="bold", fontsize=9)

# Plot 6: Multiclass ROC
ax6 = fig.add_subplot(gs[2, :2])
y_bin = label_binarize(y_te, classes=[0, 1, 2])
ls_ = ["-", "--", ":"]
for ci, cn in enumerate(class_names):
    for (probs, lbl, col) in [
        (y_prob_gbm, "GBM",   "#1976D2"),
        (y_prob_svm, "SVM",   "#E64A19"),
        (y_prob_st,  "Stack", "#388E3C")
    ]:
        fpr, tpr, _ = roc_curve(y_bin[:, ci], probs[:, ci])
        auc = roc_auc_score(y_bin[:, ci], probs[:, ci])
        ax6.plot(fpr, tpr, lw=1.5, color=col, ls=ls_[ci],
                 label=f"{lbl}|{cn} AUC={auc:.2f}")
ax6.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
ax6.set_xlabel("False Positive Rate"); ax6.set_ylabel("True Positive Rate")
ax6.set_title("Multiclass ROC Curves (One-vs-Rest)", fontweight="bold")
ax6.legend(fontsize=6.5, ncol=3)

# Plot 7: Permutation importance
ax7 = fig.add_subplot(gs[2, 2])
pi_plot = pi_df.head(10)
col_pi = ["#d32f2f" if v > 0 else "#9E9E9E" for v in pi_plot["Mean"][::-1]]
ax7.barh(pi_plot["Feature"][::-1], pi_plot["Mean"][::-1],
         xerr=pi_plot["Std"][::-1], color=col_pi, capsize=3)
ax7.axvline(0, color="black", lw=0.8)
ax7.set_xlabel("Mean Δ F1")
ax7.set_title("Permutation Importance\n(GBM, n_repeats=20)", fontweight="bold", fontsize=9)

# Plots 8-9: Learning curves
# FIXED: use svm_pipeline (with scaler) instead of raw svm for learning curve
for ci, (model, lbl, col) in enumerate([
    (gbm,          "GBM", "#1976D2"),
    (svm_pipeline, "SVM", "#E64A19")
]):
    ax = fig.add_subplot(gs[3, ci])
    ts, tr_sc, va_sc = learning_curve(
        model, X, y, cv=5, scoring="f1_weighted",
        train_sizes=np.linspace(0.2, 1.0, 6), n_jobs=-1)
    ax.plot(ts, tr_sc.mean(1), "o-", color=col, label="Train F1")
    ax.fill_between(ts, tr_sc.mean(1)-tr_sc.std(1),
                    tr_sc.mean(1)+tr_sc.std(1), alpha=0.15, color=col)
    ax.plot(ts, va_sc.mean(1), "s--", color=col, alpha=0.7, label="Val F1")
    ax.fill_between(ts, va_sc.mean(1)-va_sc.std(1),
                    va_sc.mean(1)+va_sc.std(1), alpha=0.1, color=col)
    ax.set_xlabel("Training Samples"); ax.set_ylabel("Weighted F1")
    ax.set_title(f"Learning Curve — {lbl}", fontweight="bold", fontsize=9)
    ax.legend(fontsize=8)

# Plot 10: Mutual information
ax10 = fig.add_subplot(gs[3, 2])
mi_plot = mi_df.head(10)
ax10.barh(mi_plot["Feature"][::-1], mi_plot["MI"][::-1],
          color=sns.color_palette("viridis", 10)[::-1])
ax10.set_xlabel("Mutual Information")
ax10.set_title("Feature Relevance\n(Mutual Information)", fontweight="bold", fontsize=9)

# SAVE PLOT
plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"Plot saved: {PLOT_PATH}")

# 10. FINAL SUMMARY
print("\n" + "-" * 65)
print("  FINAL RESULTS TABLE")
print("-" * 65)
summary = pd.DataFrame({
    "Model":       ["GBM (RandomizedCV)", "SVM (GridSearchCV)", "Stacking Ensemble"],
    "Test Acc":    [f"{acc_gbm:.4f}", f"{acc_svm:.4f}", f"{acc_st:.4f}"],
    "Weighted F1": [f"{f1_gbm:.4f}",  f"{f1_svm:.4f}",  f"{f1_st:.4f}"],
    "Log Loss":    [f"{ll_gbm:.4f}",  f"{ll_svm:.4f}",  f"{ll_st:.4f}"],
    "CV F1":       [f"{cv_gbm.mean():.4f}±{cv_gbm.std():.4f}",
                    f"{cv_svm.mean():.4f}±{cv_svm.std():.4f}",
                    f"{cv_st.mean():.4f}±{cv_st.std():.4f}"]
})
print(summary.to_string(index=False))

best = ["GBM", "SVM", "Stacking"][np.argmax([f1_gbm, f1_svm, f1_st])]
print(f"\n  ✔  Recommended Model: {best}")
print("\nProject Execution Completed Successfully.")

# 11. DISPLAY IMAGE AFTER SUCCESSFUL EXECUTION
print("\n[DISPLAY] Opening output plot...")

def show_image_tkinter(path):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("Predicting Pharmacy Delivery  Feedback Using Machine Learning")
    root.configure(bg="#0a0e17")

    img = Image.open(path)
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    scale = min((screen_w - 40) / img.width, (screen_h - 60) / img.height)
    new_w = int(img.width * scale)
    new_h = int(img.height * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    tk_img = ImageTk.PhotoImage(img)

    frame = tk.Frame(root, bg="#0a0e17")
    frame.pack(fill=tk.BOTH, expand=True)

    canvas = tk.Canvas(frame, bg="#0a0e17", highlightthickness=0)
    scroll_y = tk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
    scroll_x = tk.Scrollbar(root, orient=tk.HORIZONTAL, command=canvas.xview)

    canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

    scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
    scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)
    canvas.configure(scrollregion=canvas.bbox(tk.ALL))

    # Mouse-wheel scrolling
    canvas.bind("<MouseWheel>",
                lambda e: canvas.yview_scroll(-1*(e.delta//120), "units"))

    root.geometry(f"{min(new_w + 20, screen_w)}x{min(new_h + 40, screen_h)}")
    root.mainloop()

show_image_tkinter(PLOT_PATH)