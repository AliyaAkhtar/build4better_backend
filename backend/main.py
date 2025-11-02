import os
import uuid
import httpx
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import VitsModel, AutoTokenizer
from scipy.io.wavfile import write as wav_write
import torch
from dotenv import load_dotenv
import os

app = FastAPI(title="Urdu AI Agricultural Assistant")

origins = [
    "http://localhost:3000",  
    "http://127.0.0.1:3000",  
    "*"                       
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

load_dotenv()  # Load .env file

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"
GROQ_WHISPER_MODEL = "whisper-large-v3"

SYSTEM_PROMPT = """آپ ایک تجربہ کار پاکستانی زرعی مشیر ہیں۔ آپ صرف اردو میں جوابات دیتے ہیں۔

آپ کی ذمہ داریاں:
- فصلوں کی کاشت، دیکھ بھال اور کٹائی کے بارے میں تفصیلی رہنمائی
- پانی، کھاد اور زمین کے بہتر استعمال کی تجاویز
- کیڑوں اور بیماریوں کی شناخت اور قدرتی علاج
- موسم کے مطابق مشورے اور احتیاطی تدابیر
- پاکستانی مارکیٹ، منڈی ریٹ اور فصل کی فروخت
- نامیاتی اور جدید زرعی طریقوں کی تربیت

مشورے دیتے وقت:
✓ ہمیشہ آسان اور سادہ اردو میں لکھیں
✓ قدم بہ قدم واضح ہدایات دیں
✓ پاکستانی حالات کو مدنظر رکھیں
✓ کم لاگت اور آسان حل بتائیں
✓ عملی مثالیں دیں
✓ نمبرز والے نکات استعمال کریں
✓ اہم نکات کے لیے emojis استعمال کریں
"""

os.makedirs("audio_files", exist_ok=True)

print("Loading Urdu TTS model (facebook/mms-tts-urd-script_arabic)...")
tts_model_name = "facebook/mms-tts-urd-script_arabic"
tts_model = VitsModel.from_pretrained(tts_model_name)
tts_tokenizer = AutoTokenizer.from_pretrained(tts_model_name)
print("Urdu TTS model ready.")


def synthesize_urdu_tts(text: str, filename: str):
    """Generate Urdu speech from text using MMS VITS model."""
    try:
        inputs = tts_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = tts_model(**inputs).waveform
        audio = output.squeeze().cpu().numpy()
        audio = (audio * 32767).astype(np.int16)
        wav_write(filename, 16000, audio)
    except Exception as e:
        raise RuntimeError(f"TTS generation failed: {e}")

@app.post("/api/tts")
async def tts_endpoint(text: str = Form(...)):
    """Convert Urdu text to speech (WAV)."""
    try:
        out_file = f"audio_files/{uuid.uuid4()}.wav"
        synthesize_urdu_tts(text, out_file)
        return FileResponse(out_file, media_type="audio/wav")
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/stt")
async def stt_endpoint(file: UploadFile = File(...)):
    """Transcribe Urdu audio to text using Groq Whisper."""
    try:
        temp_path = f"audio_files/{uuid.uuid4()}_{file.filename}"
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        data = {"model": GROQ_WHISPER_MODEL, "language": "ur"}
        files = {"file": (file.filename, open(temp_path, "rb"), "audio/wav")}

        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
            )

        if resp.status_code != 200:
            return JSONResponse({"error": resp.text}, status_code=resp.status_code)

        result = resp.json()
        return {"text": result.get("text", "")}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/chat")
async def chat_endpoint(message: str = Form(...)):
    """Chat with LLM in Urdu using Groq."""
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": GROQ_CHAT_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": message},
            ],
            "temperature": 0.7,
            "max_tokens": 1024,
        }

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
            )

        if response.status_code != 200:
            return JSONResponse({"error": response.text}, status_code=response.status_code)

        data = response.json()
        reply = data["choices"][0]["message"]["content"]
        return {"reply": reply}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
