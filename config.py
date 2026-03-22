# -*- coding: utf-8 -*-
"""
config.py - Hey Pakize Uyandırma Kelimesi Algılama Sistemi
Merkezi ayar dosyası: ses parametreleri, MFCC parametreleri, dosya yolları.
"""

import os

# ============================================================
# Proje kök dizini (bu dosyanın bulunduğu klasör)
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# Ses Parametreleri
# ============================================================
SAMPLE_RATE = 16000        # Örnekleme frekansı (Hz)
DURATION = 3.0             # Her kaydın süresi (saniye)
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)  # Toplam örnek sayısı (16000)

# ============================================================
# MFCC Parametreleri
# ============================================================
N_MFCC = 13               # MFCC katsayı sayısı
N_FFT = 512                # FFT pencere boyutu
HOP_LENGTH = 256           # Atlama uzunluğu

# ============================================================
# Veri Klasörleri
# ============================================================
DATA_DIR = os.path.join(BASE_DIR, "data")
POSITIVE_DIR = os.path.join(DATA_DIR, "positive")   # "Hey Pakize" kayıtları
NEGATIVE_DIR = os.path.join(DATA_DIR, "negative")   # Negatif kayıtlar

# ============================================================
# Çıktı Klasörü ve Dosya Yolları
# ============================================================
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DATASET_CSV = os.path.join(OUTPUT_DIR, "dataset.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, "model.pkl")
SCALER_PATH = os.path.join(OUTPUT_DIR, "scaler.pkl")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
DATA_DISTRIBUTION_PATH = os.path.join(OUTPUT_DIR, "data_distribution.png")

# ============================================================
# Klasörleri otomatik oluştur
# ============================================================
for folder in [POSITIVE_DIR, NEGATIVE_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)
