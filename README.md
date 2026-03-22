# Hey Pakize - Uyandırma Kelimesi Algılama Sistemi

"Hey Pakize" uyandırma kelimesini algılamak için MFCC öznitelik çıkarımı ve SVM sınıflandırıcı kullanan Python tabanlı bir makine öğrenmesi projesi.

## Özellikler

- WAV dosyalarını otomatik standartlaştırma (16 kHz, mono, 3 saniye)
- MFCC tabanlı sabit boyutlu öznitelik çıkarımı
- SVM (RBF kernel) ile GridSearchCV hiperparametre optimizasyonu
- Eğitim / Doğrulama / Test ayrımı (60/20/20)
- Accuracy, Precision, Recall, F1-Score ve Confusion Matrix
- Dosyadan tahmin (WAV)
- Mikrofondan canlı tahmin

---

## Kurulum

### 1. Sanal Ortam Oluşturma

```bash
cd c:\Users\Acer\Desktop\pakize
python -m venv venv
venv\Scripts\activate
```

### 2. Bağımlılıkları Yükleme

```bash
pip install -r requirements.txt
```

---

## Veri Hazırlama

Ses dosyalarınızı aşağıdaki klasörlere yerleştirin:

```
data/
├── positive/    ← "Hey Pakize" içeren WAV dosyaları
│   ├── hey_pakize_01.wav
│   ├── hey_pakize_02.wav
│   └── ...
└── negative/    ← Diğer sesler, gürültü, benzer yanlış ifadeler
    ├── gurultu_01.wav
    ├── baska_kelime_01.wav
    └── ...
```

**Önemli Notlar:**
- Dosyalar `.wav` formatında olmalıdır.
- Herhangi bir örnekleme frekansı ve sürede olabilir; sistem otomatik olarak 16 kHz, mono, 3 saniye'ye dönüştürür.
- Kısa kayıtlar sıfır-padding ile uzatılır, uzun kayıtlar kırpılır.
- Dengeli veri seti için pozitif ve negatif örnek sayılarını yaklaşık eşit tutmaya çalışın.
- En az 6 toplam örnek gereklidir (eğitim/test ayrımı için).

---

## Kullanım

### Adım 1: CSV Veri Seti Üretimi

```bash
python generate_dataset.py
```

Bu komut:
- `data/positive/` ve `data/negative/` klasörlerindeki tüm WAV dosyalarını okur
- Her dosyadan MFCC öznitelikleri çıkarır
- `output/dataset.csv` dosyasına kaydeder

### Adım 2: Model Eğitimi ve Değerlendirme

```bash
python train_model.py
```

Bu komut:
- CSV veri setini yükler
- Veriyi eğitim (%60), doğrulama (%20) ve test (%20) olarak böler
- SVM modelini GridSearchCV ile eğitir
- Test seti üzerinde Accuracy, Precision, Recall, F1-Score hesaplar
- Sınıflandırma raporu ve Confusion Matrix yazdırır
- Modeli `output/model.pkl` dosyasına kaydeder
- Scaler'ı `output/scaler.pkl` dosyasına kaydeder
- `output/confusion_matrix.png` ve `output/data_distribution.png` görsellerini üretir

### Adım 3: Dosyadan Tahmin

```bash
python predict_file.py <dosya_yolu.wav>
```

Örnek:
```bash
python predict_file.py test_ses.wav
```

Çıktı:
```
>>> Hey Pakize detected! <<<
```
veya
```
>>> Not detected. <<<
```

### Adım 4: Mikrofondan Tahmin

```bash
python predict_mic.py
```

Bu komut:
- Mikrofondan 3 saniyelik ses kaydı alır
- Kaydı işler ve tahmin yapar
- Sonucu ekrana yazdırır

> **Not:** Mikrofon kullanılamıyorsa (bağlı değil, izin yok vb.) anlaşılır hata mesajı verilir. Bu durumda dosyadan tahmin (`predict_file.py`) kesin çalışır.

### Adım 5: Arayüzden Mikrofondan Tahmin

```bash
python predict_mic_gui.py
```

Bu komut:
- 3 saniyelik mikrofon kaydını başlatır
- Kayıt bitince tahmini arayüzde gösterir
- Karar skorunu durum alanında gösterir

---

## Proje Dosyaları

| Dosya | Açıklama |
|-------|----------|
| `config.py` | Merkezi ayarlar (ses parametreleri, yollar) |
| `preprocess.py` | Ses ön işleme ve MFCC öznitelik çıkarma |
| `generate_dataset.py` | WAV dosyalarından CSV veri seti üretimi |
| `train_model.py` | SVM model eğitimi, değerlendirme ve kaydetme |
| `predict_file.py` | WAV dosyasından tahmin |
| `predict_mic.py` | Mikrofondan canlı tahmin |
| `predict_mic_gui.py` | Mikrofondan tahmin için PyQt6 arayüzü |
| `requirements.txt` | Python bağımlılıkları |

---

## Çıktı Dosyaları

| Dosya | Açıklama |
|-------|----------|
| `output/dataset.csv` | MFCC öznitelikleri ve etiketler |
| `output/model.pkl` | Eğitilmiş SVM modeli |
| `output/scaler.pkl` | Öznitelik ölçekleyici (StandardScaler) |
| `output/confusion_matrix.png` | Confusion Matrix görseli |
| `output/data_distribution.png` | Veri dağılımı görseli |

---

## Teknik Detaylar

- **Örnekleme Frekansı:** 16.000 Hz
- **Kayıt Süresi:** 3 saniye (48.000 örnek)
- **MFCC Katsayıları:** 13
- **Öznitelik Boyutu:** 26 (13 ortalama + 13 standart sapma)
- **Sınıflandırıcı:** SVM (RBF kernel)
- **Hiperparametre Arama:** GridSearchCV (C, gamma)
