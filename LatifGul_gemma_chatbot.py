r"""
Amaç:
    vLLM üzerinde çalışan Gemma 3 4B modeline bağlanmak
    ve Türkçe yanıt veren bir terminal chatbot'u geliştirmek.

Adımlar:
    1. Gerekli kütüphaneleri içe aktar.
    2. .env dosyasından bağlantı bilgilerini oku.
    3. vLLM adresiyle OpenAI uyumlu istemciyi oluştur.
    4. Chatbot'un Türkçe yanıt vermesi için sistem mesajını yaz.
    5. Model parametrelerini belirle ve tek bir soruyla bağlantıyı test et.
    6. Terminalden mesaj alan bir konuşma döngüsü kur.
    7. Yanıtları göster, çıkış komutlarını ve bağlantı hatalarını yönet.

Docker (PowerShell):
    Mevcut container'ı başlatmak için:
    docker start gemma3

    Aynı ayarlarla yeni container oluşturmak için:
    docker run --name gemma3 --gpus all -p 127.0.0.1:8000:8000 `
      -v "C:\AI\gemma-3-4b-it:/model:ro" vllm/vllm-openai:v0.10.2 `
      --model /model --served-model-name google/gemma-3-4b-it `
      --quantization bitsandbytes --load-format bitsandbytes `
      --gpu-memory-utilization 0.85 --max-model-len 1024 --max-num-seqs 1 `
      --max-num-batched-tokens 1024 --limit-mm-per-prompt.image 0 --enforce-eager
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

load_dotenv(Path(__file__).with_name(".env"))

base_url = os.getenv("VLLM_BASE_URL")
api_key = os.getenv("API_KEY") or "dummy-key"
model_name = os.getenv("MODEL_NAME") or "google/gemma-3-4b-it"

if not base_url:
    raise SystemExit(".env dosyasında VLLM_BASE_URL ayarını belirt.")

client = OpenAI(base_url=base_url, api_key=api_key)

system_prompt = (
    "Sen Türkçe yanıt veren bir yapay zekâ asistanısın. "
    "Kullanıcının sorularına kısa ve anlaşılır cevaplar ver. "
    "Yazım hatası varsa ve anlamı açıksa önce 'Düzeltilmiş: ' "
    "yazarak düzelttiğin cümleyi göster, ardından soruyu cevapla. "
    "Anlamı belirsizse kısa bir açıklama iste. "
    "Yazım hatası yoksa doğrudan cevap ver. "
    "Güncel verilere erişimin yoksa bunu belirt. "
    "Kendini bir yapay zekâ asistanı olarak tanıt."
)

while True:
    user_message = input("Sen: ").strip()

    if user_message.lower() in {"q", "quit", "exit", "çıkış"}:
        print("Gemma: Görüşürüz!")
        break

    if not user_message:
        continue

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            top_p=0.9,
            # 1024 tokenlık bağlamda sistem ve kullanıcı mesajına yer ayır.
            max_tokens=512,
        )
    except APIConnectionError:
        print("Gemma: vLLM'e bağlanamadım. Docker'daki gemma3 container'ını kontrol et.")
        continue
    except APIStatusError as error:
        print(f"Gemma: vLLM isteği başarısız oldu (HTTP {error.status_code}).")
        continue

    print("Gemma:", response.choices[0].message.content)
