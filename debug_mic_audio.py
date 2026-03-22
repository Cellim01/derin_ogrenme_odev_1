import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import config

def record_and_save():
    print(f"Mikrofon kaydı başlıyor ({config.DURATION} saniye)...")
    print("Lütfen 'Hey Pakize' deyin...")
    
    try:
        # Ses kaydı al
        audio = sd.rec(
            frames=int(config.SAMPLE_RATE * config.DURATION),
            samplerate=config.SAMPLE_RATE,
            channels=1,       # Mono
            dtype="float32",
        )
        sd.wait()  # Kayıt tamamlanana kadar bekle
        print("Kayıt tamamlandı!")

        # float32'den int16'ya çevir (WAV formatı için genel standart)
        audio_int16 = np.int16(audio * 32767)
        
        # Dosyaya kaydet
        filename = "test_mikrofon_kaydi.wav"
        wav.write(filename, config.SAMPLE_RATE, audio_int16)
        
        print(f"\nKaydedilen ses şuraya kaydedildi: {filename}")
        print("Lütfen bu dosyayı açıp sesinizin net, anlaşılır ve yeterince yüksek olup olmadığını dinleyin.")
        print("Eğer ses çok kısık veya gürültülüyse sorun mikrofon ayarlarınızdadır.")
        
    except Exception as e:
        print(f"Hata: {e}")

if __name__ == "__main__":
    record_and_save()
