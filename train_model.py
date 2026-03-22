# -*- coding: utf-8 -*-
"""
train_model.py - SVM Model Eğitimi ve Değerlendirme
CSV veri setini okur, eğitim/doğrulama/test ayrımı yapar,
SVM modeli eğitir, değerlendirir, kaydeder ve görseller üretir.

Kullanım:
    python train_model.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # GUI olmadan çalışabilmesi için
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import config


def load_dataset():
    """CSV dosyasından veri setini yükler."""
    if not os.path.isfile(config.DATASET_CSV):
        print(f"[HATA] Veri seti bulunamadı: {config.DATASET_CSV}")
        print("Önce 'python generate_dataset.py' komutunu çalıştırın.")
        sys.exit(1)

    df = pd.read_csv(config.DATASET_CSV)
    print(f"Veri seti yüklendi: {df.shape[0]} örnek, {df.shape[1]} sütun")
    return df


def plot_data_distribution(df):
    """Pozitif/negatif sınıf dağılımını görselleştirir."""
    counts = df["label"].value_counts().sort_index()
    labels = ["Negatif (0)", "Pozitif (1)"]
    colors = ["#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.8)

    # Çubukların üstüne sayıları yaz
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=12,
        )

    ax.set_title("Veri Seti Sınıf Dağılımı", fontsize=14, fontweight="bold")
    ax.set_ylabel("Örnek Sayısı", fontsize=12)
    ax.set_xlabel("Sınıf", fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.DATA_DISTRIBUTION_PATH, dpi=150)
    plt.close()
    print(f"Veri dağılımı görseli kaydedildi: {config.DATA_DISTRIBUTION_PATH}")


def plot_confusion_matrix(y_true, y_pred):
    """Confusion matrix görselleştirir ve kaydeder."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Negatif (0)", "Pozitif (1)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
        annot_kws={"size": 14},
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen", fontsize=12)
    ax.set_ylabel("Gerçek", fontsize=12)

    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    print(f"Confusion matrix görseli kaydedildi: {config.CONFUSION_MATRIX_PATH}")


def train_and_evaluate():
    """Ana eğitim ve değerlendirme akışı."""
    # 1. Veri setini yükle
    df = load_dataset()

    # Minimum veri kontrolü
    if df.shape[0] < 6:
        print("[HATA] En az 6 örnek gereklidir (train/val/test ayrımı için).")
        sys.exit(1)

    # 2. Veri dağılımı görseli
    plot_data_distribution(df)

    # 3. Öznitelikler (X) ve etiketler (y) ayır
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    # 4. Eğitim / Doğrulama / Test ayrımı (60% / 20% / 20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )
    # 0.25 * 0.80 = 0.20 → toplam: 60/20/20

    print(f"\nEğitim seti   : {X_train.shape[0]} örnek")
    print(f"Doğrulama seti: {X_val.shape[0]} örnek")
    print(f"Test seti     : {X_test.shape[0]} örnek")

    # 5. Öznitelik ölçekleme (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 6. SVM ile GridSearchCV (eğitim + doğrulama üzerinde)
    print("\nSVM modeli eğitiliyor (GridSearchCV ile hiperparametre arama)...")
    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.1],
        "kernel": ["rbf"],
    }

    # Eğitim ve doğrulama setlerini birleştirip cross-validation için kullan
    X_train_full = np.vstack([X_train_scaled, X_val_scaled])
    y_train_full = np.concatenate([y_train, y_val])

    svm = SVC(random_state=42, class_weight="balanced")
    grid_search = GridSearchCV(
        svm, param_grid, cv=3, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train_full, y_train_full)

    best_model = grid_search.best_estimator_
    print(f"En iyi parametreler: {grid_search.best_params_}")
    print(f"En iyi CV F1 skoru : {grid_search.best_score_:.4f}")

    # 7. Test seti üzerinde değerlendirme
    y_pred = best_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n{'='*50}")
    print("TEST SETİ SONUÇLARI")
    print(f"{'='*50}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"\nDetaylı Sınıflandırma Raporu:")
    print(classification_report(y_test, y_pred, target_names=["Negatif", "Pozitif"], zero_division=0))

    # 8. Confusion matrix görseli
    plot_confusion_matrix(y_test, y_pred)

    # 9. Model ve scaler kaydet
    joblib.dump(best_model, config.MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)
    print(f"Model kaydedildi : {config.MODEL_PATH}")
    print(f"Scaler kaydedildi: {config.SCALER_PATH}")

    print(f"\n{'='*50}")
    print("Eğitim tamamlandı!")
    print(f"{'='*50}")


if __name__ == "__main__":
    train_and_evaluate()
