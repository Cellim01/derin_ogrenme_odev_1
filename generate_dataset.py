# -*- coding: utf-8 -*-
"""
generate_dataset.py - CSV Veri Seti Üretici
data/positive/ ve data/negative/ klasörlerindeki WAV dosyalarını okur,
her birinden MFCC öznitelikleri çıkarır ve output/dataset.csv dosyasına yazar.

Kullanım:
    python generate_dataset.py
"""

import os
import csv
import sys
import numpy as np
import config
from preprocess import extract_features_from_file


def collect_wav_files(directory: str) -> list:
    """
    Belirtilen klasördeki tüm .wav dosyalarının tam yollarını döndürür.
    """
    wav_files = []
    if not os.path.isdir(directory):
        print(f"[UYARI] Klasör bulunamadı: {directory}")
        return wav_files

    for filename in sorted(os.listdir(directory)):
        if filename.lower().endswith(".wav"):
            wav_files.append(os.path.join(directory, filename))

    return wav_files


def generate_dataset():
    """
    Pozitif ve negatif WAV dosyalarından MFCC öznitelikleri çıkarıp
    tek bir CSV dosyasına kaydeder.
    """
    # WAV dosyalarını topla
    positive_files = collect_wav_files(config.POSITIVE_DIR)
    negative_files = collect_wav_files(config.NEGATIVE_DIR)

    print(f"Pozitif dosya sayısı : {len(positive_files)}")
    print(f"Negatif dosya sayısı : {len(negative_files)}")

    if len(positive_files) == 0 and len(negative_files) == 0:
        print("[HATA] Hiç WAV dosyası bulunamadı!")
        print(f"  Pozitif klasör: {config.POSITIVE_DIR}")
        print(f"  Negatif klasör: {config.NEGATIVE_DIR}")
        print("Lütfen ilgili klasörlere .wav dosyalarınızı yerleştirin.")
        sys.exit(1)

    # CSV sütun başlıkları (86 öznitelik + label)
    header = []
    for i in range(config.N_MFCC):
        header.append(f"mfcc_mean_{i}")
    for i in range(config.N_MFCC):
        header.append(f"mfcc_std_{i}")
    for i in range(config.N_MFCC):
        header.append(f"delta_mean_{i}")
    for i in range(config.N_MFCC):
        header.append(f"delta_std_{i}")
    for i in range(config.N_MFCC):
        header.append(f"delta2_mean_{i}")
    for i in range(config.N_MFCC):
        header.append(f"delta2_std_{i}")
    for feat in ["centroid", "rolloff", "bandwidth", "zcr"]:
        header.append(f"{feat}_mean")
        header.append(f"{feat}_std")
    header.append("label")

    rows = []
    total_processed = 0
    total_errors = 0

    # Pozitif dosyaları işle (label = 1)
    print("\n--- Pozitif dosyalar işleniyor ---")
    for filepath in positive_files:
        try:
            features = extract_features_from_file(filepath)
            row = list(features) + [1]
            rows.append(row)
            total_processed += 1
            print(f"  [OK] {os.path.basename(filepath)}")
        except Exception as e:
            total_errors += 1
            print(f"  [HATA] {os.path.basename(filepath)}: {e}")

    # Negatif dosyaları işle (label = 0)
    print("\n--- Negatif dosyalar işleniyor ---")
    for filepath in negative_files:
        try:
            features = extract_features_from_file(filepath)
            row = list(features) + [0]
            rows.append(row)
            total_processed += 1
            print(f"  [OK] {os.path.basename(filepath)}")
        except Exception as e:
            total_errors += 1
            print(f"  [HATA] {os.path.basename(filepath)}: {e}")

    # CSV dosyasına yaz
    with open(config.DATASET_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\n{'='*50}")
    print(f"Toplam işlenen  : {total_processed}")
    print(f"Toplam hata     : {total_errors}")
    print(f"CSV kaydedildi  : {config.DATASET_CSV}")
    print(f"{'='*50}")


if __name__ == "__main__":
    generate_dataset()
