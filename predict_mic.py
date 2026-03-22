# -*- coding: utf-8 -*-
"""
predict_mic.py - Mikrofondan Ses Kaydı ile Tahmin
Mikrofondan ses kaydı alır ve "Hey Pakize" algılama tahmini yapar.
Mikrofon kullanılamıyorsa anlaşılır hata mesajı verir.

Kullanım:
    python predict_mic.py
"""

import sys
import os
import numpy as np
import joblib
import config
from preprocess import extract_mfcc


def _emit(message: str, status_callback=None):
    """Mesajı hem konsola hem de varsa callback'e iletir."""
    print(message)
    if status_callback is not None:
        status_callback(message)


def record_audio(status_callback=None, raise_errors: bool = False):
    """
    Mikrofondan config.DURATION saniyelik ses kaydı alır.

    Döndürür:
        np.ndarray: Kaydedilen ses sinyali (16 kHz, mono).

    Hata:
        Mikrofon bulunamazsa veya erişim sağlanamazsa hata mesajı
        yazdırıp programı sonlandırır.
    """
    try:
        import sounddevice as sd
    except ImportError:
        msg = "[HATA] 'sounddevice' paketi yüklü değil. Yüklemek için: pip install sounddevice"
        if raise_errors:
            raise RuntimeError(msg)
        _emit("[HATA] 'sounddevice' paketi yüklü değil.", status_callback)
        _emit("Yüklemek için: pip install sounddevice", status_callback)
        sys.exit(1)

    try:
        _emit(f"Mikrofon kaydı başlıyor ({config.DURATION} saniye)...", status_callback)
        _emit("Lütfen 'Hey Pakize' deyin...", status_callback)

        # Ses kaydı al
        audio = sd.rec(
            frames=config.NUM_SAMPLES,
            samplerate=config.SAMPLE_RATE,
            channels=1,       # Mono
            dtype="float32",
        )
        sd.wait()  # Kayıt tamamlanana kadar bekle

        # (NUM_SAMPLES, 1) → (NUM_SAMPLES,) dönüşümü
        audio = audio.flatten()

        _emit("Kayıt tamamlandı!", status_callback)
        return audio

    except sd.PortAudioError as e:
        msg = f"[HATA] Mikrofon erişim hatası: {e}"
        if raise_errors:
            raise RuntimeError(msg)
        _emit(f"\n{msg}", status_callback)
        _emit("Olası sebepler:", status_callback)
        _emit("  - Bilgisayarınıza mikrofon bağlı değil.", status_callback)
        _emit("  - Mikrofon erişim izni verilmemiş.", status_callback)
        _emit("  - Başka bir uygulama mikrofonu kullanıyor.", status_callback)
        _emit("\nAlternatif olarak dosyadan tahmin yapabilirsiniz:", status_callback)
        _emit("  python predict_file.py <dosya_yolu.wav>", status_callback)
        sys.exit(1)
    except Exception as e:
        msg = f"[HATA] Beklenmeyen mikrofon hatası: {e}"
        if raise_errors:
            raise RuntimeError(msg)
        _emit(f"\n{msg}", status_callback)
        _emit("Alternatif olarak dosyadan tahmin yapabilirsiniz:", status_callback)
        _emit("  python predict_file.py <dosya_yolu.wav>", status_callback)
        sys.exit(1)


def predict_from_microphone(status_callback=None, raise_errors: bool = False, return_details: bool = False):
    """Mikrofondan kayıt alır ve tahmin yapar."""
    # Model ve scaler kontrolü
    if not os.path.isfile(config.MODEL_PATH):
        msg = f"[HATA] Model dosyası bulunamadı: {config.MODEL_PATH}"
        if raise_errors:
            raise FileNotFoundError(msg)
        _emit(msg, status_callback)
        _emit("Önce 'python train_model.py' komutunu çalıştırın.", status_callback)
        sys.exit(1)

    if not os.path.isfile(config.SCALER_PATH):
        msg = f"[HATA] Scaler dosyası bulunamadı: {config.SCALER_PATH}"
        if raise_errors:
            raise FileNotFoundError(msg)
        _emit(msg, status_callback)
        _emit("Önce 'python train_model.py' komutunu çalıştırın.", status_callback)
        sys.exit(1)

    # Model ve scaler yükle
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    # Mikrofondan kayıt al
    audio = record_audio(status_callback=status_callback, raise_errors=raise_errors)

    # MFCC öznitelik çıkar
    features = extract_mfcc(audio)

    # Ölçekle ve tahmin et
    features_scaled = scaler.transform(features.reshape(1, -1))
    prediction = model.predict(features_scaled)[0]

    # Karar fonksiyonu skoru
    decision_score = model.decision_function(features_scaled)[0]

    # Model prediction (0.0 threshold) yerine özel eşik değeri belirle
    # Skoru ne kadar yüksek tutarsak o kadar seçici olur (az yanlış alarm)
    THRESHOLD = 0.0
    
    # Karar ver
    prediction = 1 if decision_score > THRESHOLD else 0

    _emit(f"\n{'='*50}", status_callback)
    if prediction == 1:
        _emit(">>> Hey Pakize detected! <<<", status_callback)
    else:
        _emit(">>> Not detected. <<<", status_callback)
    _emit(f"Karar skoru: {decision_score:.4f} (Eşik: {THRESHOLD})", status_callback)
    _emit(f"{'='*50}", status_callback)

    if return_details:
        return prediction, decision_score, THRESHOLD
    return prediction


def main():
    """Ana fonksiyon."""
    print("Hey Pakize - Mikrofondan Algılama")
    print("-" * 40)
    predict_from_microphone()


if __name__ == "__main__":
    main()
