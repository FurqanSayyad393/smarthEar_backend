# interview.py
import speech_recognition as sr

def transcribe_audio(path: str, language: str = "en-US") -> dict:
    r = sr.Recognizer()
    try:
        with sr.AudioFile(path) as source:
            audio = r.record(source)
    except Exception as e:
        return {"transcript": "", "error": f"cannot_open_audio: {e}"}

    try:
        text = r.recognize_google(audio, language=language)
        return {"transcript": text}
    except sr.UnknownValueError:
        return {"transcript": "", "error": "could_not_understand_audio"}
    except sr.RequestError as e:
        return {"transcript": "", "error": f"request_error:{e}"}
