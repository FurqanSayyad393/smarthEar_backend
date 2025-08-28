# face_match.py
import face_recognition
import numpy as np
from PIL import Image
import os
import uuid

def clean_image(path):
    """Convert any image to clean RGB PNG before face recognition"""
    try:
        img = Image.open(path).convert("RGB")
        clean_path = f"{uuid.uuid4()}.png"
        img.save(clean_path, format="PNG")  # Save cleaned PNG
        return clean_path
    except Exception as e:
        return None

def compare_faces(img_path1, img_path2):
    try:
        clean1 = clean_image(img_path1)
        clean2 = clean_image(img_path2)

        if not clean1 or not clean2:
            return {"error": "Could not open one or both images. Make sure they are valid JPG/PNG."}

        # Load cleaned images for face recognition
        img1 = face_recognition.load_image_file(clean1)
        img2 = face_recognition.load_image_file(clean2)

        enc1 = face_recognition.face_encodings(img1)
        enc2 = face_recognition.face_encodings(img2)

        # Clean temp files
        os.remove(clean1)
        os.remove(clean2)

        if len(enc1) == 0 or len(enc2) == 0:
            return {"error": "No faces detected in one or both images."}

        match_result = face_recognition.compare_faces([enc1[0]], enc2[0])[0]
        distance = face_recognition.face_distance([enc1[0]], enc2[0])[0]

        return {
            "match": bool(match_result),
            "distance": float(distance)
        }

    except Exception as e:
        return {"error": f"Internal error: {str(e)}"}
