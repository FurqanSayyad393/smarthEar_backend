import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

import resume_parser
import jd_matcher
import face_match
import interview

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="SmartHear Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ UI Route ------------------
@app.get("/")
async def root_ui():
    return FileResponse("static/index.html")
# ------------------------------------------------

# ----------- Improved File Saving ---------------
async def _save_upload_file(upload_file: UploadFile, dest_path: str):
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    await upload_file.close()
    return dest_path
# ------------------------------------------------

@app.post("/parse_resume")
async def parse_resume_endpoint(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    resume_id = str(uuid.uuid4())
    filename = f"{resume_id}{ext}"
    path = os.path.join(UPLOAD_DIR, filename)
    await _save_upload_file(file, path)

    json_path = os.path.join(UPLOAD_DIR, f"{resume_id}.json")
    parsed = resume_parser.parse_resume(path, save_to=json_path)
    return JSONResponse({"resume_id": resume_id, "parsed": parsed})

@app.post("/match_jd")
async def match_jd_endpoint(
    jd_text: str = Form(...),
    resume_file: UploadFile = File(None),
    resume_text: str = Form(None)
):
    if resume_file:
        ext = os.path.splitext(resume_file.filename)[1].lower()
        resume_id = str(uuid.uuid4())
        path = os.path.join(UPLOAD_DIR, f"{resume_id}{ext}")
        await _save_upload_file(resume_file, path)
        parsed = resume_parser.parse_resume(path)
        resume_text = parsed["raw_text"]

    if not resume_text:
        raise HTTPException(status_code=400, detail="Either resume_file or resume_text must be provided")

    scores = jd_matcher.similarity_score(resume_text, jd_text)
    return JSONResponse({"jd_text": jd_text, "scores": scores})

@app.post("/face_match")
async def face_match_endpoint(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    """
    Compare two face images and return match result.
    """
    path_a = os.path.join(UPLOAD_DIR, f"a_{file_a.filename}")
    path_b = os.path.join(UPLOAD_DIR, f"b_{file_b.filename}")

    # Save files properly
    await _save_upload_file(file_a, path_a)
    await _save_upload_file(file_b, path_b)

    # Call face matching
    result = face_match.compare_faces(path_a, path_b)
    return JSONResponse(result)

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...)):
    """
    Transcribe an audio file to text.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".wav", ".mp3"]:
        return JSONResponse({"error": "Only .wav or .mp3 files are supported"})

    path = os.path.join(UPLOAD_DIR, f"audio_{uuid.uuid4()}{ext}")
    await _save_upload_file(file, path)
    result = interview.transcribe_audio(path)
    return JSONResponse(result)
