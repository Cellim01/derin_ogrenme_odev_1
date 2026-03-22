# -*- coding: utf-8 -*-
"""
predict_file.py - WAV Dosyasından Tahmin
Kaydedilmiş SVM modelini kullanarak verilen bir .wav dosyası üzerinde
"Hey Pakize" algılama tahmini yapar.

Kullanım:
    python predict_file.py <dosya_yolu.wav>

Örnek:
    python predict_file.py test_audio.wav
"""

import sys
import os
import numpy as np
import joblib
import config
from preprocess import extract_features_from_file


def predict_from_file(filepath: str):
    """
    Verilen WAV dosyasını işler ve tahmin yapar.

    Parametreler:
        filepath (str): WAV dosyasının yolu.
    """
    # Dosya kontrolü
    if not os.path.isfile(filepath):
        print(f"[HATA] Dosya bulunamadı: {filepath}")
        sys.exit(1)

    # Model ve scaler kontrolü
    if not os.path.isfile(config.MODEL_PATH):
        print(f"[HATA] Model dosyası bulunamadı: {config.MODEL_PATH}")
        print("Önce 'python train_model.py' komutunu çalıştırın.")
        sys.exit(1)

    if not os.path.isfile(config.SCALER_PATH):
        print(f"[HATA] Scaler dosyası bulunamadı: {config.SCALER_PATH}")
        print("Önce 'python train_model.py' komutunu çalıştırın.")
        sys.exit(1)

    # Model ve scaler yükle
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    # Öznitelik çıkar
    print(f"Dosya işleniyor: {filepath}")
    features = extract_features_from_file(filepath)

    # Ölçekle ve tahmin et
    features_scaled = scaler.transform(features.reshape(1, -1))
    prediction = model.predict(features_scaled)[0]

    # Karar fonksiyonu skoru (güven göstergesi)
    decision_score = model.decision_function(features_scaled)[0]

    print(f"\n{'='*50}")
    if prediction == 1:
        print(">>> Hey Pakize detected! <<<")
    else:
        print(">>> Not detected. <<<")
    print(f"Karar skoru: {decision_score:.4f}")
    print(f"{'='*50}")

    return prediction


def main():
    """CLI giriş noktası."""
    if len(sys.argv) < 2:
        print("Kullanım: python predict_file.py <dosya_yolu.wav>")
        print("Örnek  : python predict_file.py test_audio.wav")
        sys.exit(1)

    filepath = sys.argv[1]
    predict_from_file(filepath)


if __name__ == "__main__":
    main()
