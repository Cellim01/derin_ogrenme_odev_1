# -*- coding: utf-8 -*-
"""
preprocess.py - Ses Ön İşleme ve MFCC Öznitelik Çıkarma
- WAV dosyalarını 16 kHz, mono, 1 saniye olarak standartlaştırır.
- Kısa kayıtları sıfır-padding ile uzatır, uzun kayıtları kırpar.
- MFCC tabanlı sabit boyutlu öznitelik vektörü çıkarır.
"""

import numpy as np
import librosa
import config


def load_and_standardize(filepath: str) -> np.ndarray:
    """
    Bir WAV dosyasını yükler ve standartlaştırır.

    Adımlar:
      1. Dosyayı librosa ile yükler (otomatik mono dönüşüm).
      2. Hedef örnekleme frekansına (16 kHz) yeniden örnekler.
      3. Sinyal kısaysa sıfır-padding ile uzatır.
      4. Sinyal uzunsa kırpar.

    Parametreler:
        filepath (str): WAV dosyasının yolu.

    Döndürür:
        np.ndarray: Standartlaştırılmış ses sinyali (uzunluk = NUM_SAMPLES).
    """
    # Dosyayı yükle (mono olarak, orijinal sr ile)
    audio, sr = librosa.load(filepath, sr=None, mono=True)

    # Hedef örnekleme frekansına yeniden örnekle
    if sr != config.SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=config.SAMPLE_RATE)

    # Sıfır-padding (kısa sinyalleri uzat)
    if len(audio) < config.NUM_SAMPLES:
        padding = config.NUM_SAMPLES - len(audio)
        audio = np.pad(audio, (0, padding), mode="constant", constant_values=0)

    # Kırpma (uzun sinyalleri kes)
    if len(audio) > config.NUM_SAMPLES:
        audio = audio[: config.NUM_SAMPLES]

    return audio


def extract_mfcc(audio: np.ndarray) -> np.ndarray:
    """
    Standartlaştırılmış ses sinyalinden zengin öznitelikler çıkarır.

    Çıkarılan öznitelikler:
      - MFCC (13 katsayı): ortalama + std → 26 boyut
      - Delta MFCC (1. türev, zamansal değişim): ortalama + std → 26 boyut
      - Delta-Delta MFCC (2. türev, ivme): ortalama + std → 26 boyut
      - Spektral Centroid: ortalama + std → 2 boyut
      - Spektral Rolloff: ortalama + std → 2 boyut
      - Spektral Bandwidth: ortalama + std → 2 boyut
      - Zero Crossing Rate: ortalama + std → 2 boyut
      Toplam: 26 + 26 + 26 + 2 + 2 + 2 + 2 = 86 boyut

    Parametreler:
        audio (np.ndarray): Standartlaştırılmış ses sinyali.

    Döndürür:
        np.ndarray: 86 boyutlu öznitelik vektörü.
    """
    # ── 1. MFCC ──────────────────────────────────────────────
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=config.SAMPLE_RATE,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    mfcc_mean = np.mean(mfcc, axis=1)   # (13,)
    mfcc_std  = np.std(mfcc,  axis=1)   # (13,)

    # ── 2. Delta MFCC (1. türev – zamansal değişim hızı) ─────
    delta = librosa.feature.delta(mfcc, order=1)
    delta_mean = np.mean(delta, axis=1)  # (13,)
    delta_std  = np.std(delta,  axis=1)  # (13,)

    # ── 3. Delta-Delta MFCC (2. türev – ivme) ────────────────
    delta2 = librosa.feature.delta(mfcc, order=2)
    delta2_mean = np.mean(delta2, axis=1)  # (13,)
    delta2_std  = np.std(delta2,  axis=1)  # (13,)

    # ── 4. Spektral Centroid (sesin "ağırlık merkezi") ────────
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=config.SAMPLE_RATE,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
    )
    centroid_mean = np.array([np.mean(centroid)])  # (1,)
    centroid_std  = np.array([np.std(centroid)])   # (1,)

    # ── 5. Spektral Rolloff ───────────────────────────────────
    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=config.SAMPLE_RATE,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
    )
    rolloff_mean = np.array([np.mean(rolloff)])
    rolloff_std  = np.array([np.std(rolloff)])

    # ── 6. Spektral Bandwidth ─────────────────────────────────
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=config.SAMPLE_RATE,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
    )
    bandwidth_mean = np.array([np.mean(bandwidth)])
    bandwidth_std  = np.array([np.std(bandwidth)])

    # ── 7. Zero Crossing Rate (titreşim frekansı göstergesi) ──
    zcr = librosa.feature.zero_crossing_rate(
        y=audio, hop_length=config.HOP_LENGTH,
    )
    zcr_mean = np.array([np.mean(zcr)])
    zcr_std  = np.array([np.std(zcr)])

    # ── Hepsini birleştir ─────────────────────────────────────
    features = np.concatenate([
        mfcc_mean,    mfcc_std,      # 26
        delta_mean,   delta_std,     # 26
        delta2_mean,  delta2_std,    # 26
        centroid_mean, centroid_std, #  2
        rolloff_mean,  rolloff_std,  #  2
        bandwidth_mean,bandwidth_std,#  2
        zcr_mean,     zcr_std,       #  2
    ])  # Toplam: 86 boyut

    return features


def extract_features_from_file(filepath: str) -> np.ndarray:
    """
    Tek bir WAV dosyasından yükleme, standartlaştırma ve öznitelik çıkarma
    işlemlerini tek adımda gerçekleştirir.

    Parametreler:
        filepath (str): WAV dosyasının yolu.

    Döndürür:
        np.ndarray: 26 boyutlu öznitelik vektörü.
    """
    audio = load_and_standardize(filepath)
    features = extract_mfcc(audio)
    return features
