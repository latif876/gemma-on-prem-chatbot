# Gemma ile On-Prem Chatbot

Türkiye Yapay Zekâ Akademisi LLM Final Ödevi — Latif Gül

Gemma 3 4B, Docker içinde vLLM ile çalışır. Python uygulaması terminalden soru alır ve yerel sunucuya gönderir.

## Çalıştırma

1. Docker Desktop'ı aç. Mevcut container'ı `docker start gemma3` ile başlat. Yeni kurulum için Python dosyasındaki Docker komutunu kullan. Komut, yerel Gemma model klasörünü `C:\AI\gemma-3-4b-it` konumundan salt okunur bağlar. Model başka konumdaysa bu yolu değiştir.
2. `python -m pip install -r requirements.txt` komutuyla bağımlılıkları kur.
3. Python dosyasının yanında `.env` oluştur:

   ```dotenv
   VLLM_BASE_URL=http://localhost:8000/v1
   MODEL_NAME=google/gemma-3-4b-it
   ```

   Sunucuda API anahtarı kontrolü açıksa `API_KEY` değerini kendi `.env` dosyana ekle.
4. `python LatifGul_gemma_chatbot.py` ile başlat.

Çıkmak için `q`, `quit`, `exit` veya `çıkış` yaz. Her istek o anki soruyu işler. Yanıt üst sınırı 512 tokendır. Sunucunun 1024 tokenlık bağlam sınırı sistem mesajı, kullanıcı mesajı ve yanıt arasında paylaşılır.

Yerel `.env` dosyanı ve `.venv` klasörünü depoya yükleme.
