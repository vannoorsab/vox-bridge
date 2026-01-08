from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse
import speech_recognition as sr
from deep_translator import GoogleTranslator
from gtts import gTTS
from pydub import AudioSegment
import os, uuid, traceback

app = FastAPI()

TEMP_DIR = "temp"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {"message": "Voice Translator Backend is Running"}

@app.post("/translate-audio")
async def translate_audio(
    audio: UploadFile = File(...),
    source_language: str = Form(...),
    target_language: str = Form(...)
):
    try:
        uid = str(uuid.uuid4())

        input_path = f"{TEMP_DIR}/{uid}_{audio.filename}"
        wav_path = f"{TEMP_DIR}/{uid}.wav"
        output_path = f"{TEMP_DIR}/{uid}.mp3"

        # 1️⃣ Save uploaded audio
        with open(input_path, "wb") as f:
            f.write(await audio.read())

        print("✅ Audio saved:", input_path)

        # 2️⃣ Convert to WAV (mono, 16 kHz, 16-bit PCM)
        sound = AudioSegment.from_file(input_path)
        sound = sound.set_channels(1)
        sound = sound.set_frame_rate(16000)
        sound = sound.set_sample_width(2)  # 16-bit PCM
        sound.export(wav_path, format="wav")
        print("✅ Converted to WAV (mono, 16kHz, 16-bit PCM)")

        # 3️⃣ Speech → Text (tuned recognizer)
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.8

        try:
            with sr.AudioFile(wav_path) as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio_data = recognizer.record(source)

            text = recognizer.recognize_google(
                audio_data,
                language=source_language
            )
            print("📝 Recognized text:", text)

        except sr.UnknownValueError:
            return JSONResponse(
                status_code=400,
                content={"error": "Speech not clear. Please speak louder and longer (3–5 seconds)."}
            )
        except sr.RequestError as e:
            return JSONResponse(
                status_code=500,
                content={"error": f"Speech recognition service error: {e}"}
            )


        # 4️⃣ Translate
        translated = GoogleTranslator(
            source="auto",
            target=target_language
        ).translate(text)
        print("🌍 Translated text:", translated)

        # 5️⃣ Text → Speech
        gTTS(text=translated, lang=target_language).save(output_path)
        print("🔊 MP3 generated:", output_path)

        return FileResponse(
            output_path,
            media_type="audio/mpeg",
            filename="translated.mp3"
        )

    except Exception as e:
        print("❌ BACKEND ERROR")
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
