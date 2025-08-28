# resume_parser.py
import re
import os
import json
import uuid
from pdfminer.high_level import extract_text as pdf_extract_text
import docx
import spacy

# Load spaCy model (make sure you ran: python -m spacy download en_core_web_sm)
nlp = spacy.load("en_core_web_sm")

# Simple list of skills you can expand
DEFAULT_SKILLS = [
    "python","java","c++","javascript","react","flutter","django","fastapi",
    "sql","mysql","postgres","mongodb","docker","kubernetes","aws","azure",
    "nlp","tensorflow","pytorch","machine learning","data science","git"
]

PHONE_REGEX = re.compile(r'(\+?\d{1,4}[\s\-\.]?\(?\d{1,4}\)?[\s\-\.]?\d{2,4}[\s\-\.]?\d{2,4}[\s\-\.]?\d{0,4})')

def _text_from_docx(path: str) -> str:
    doc = docx.Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paragraphs)

def _text_from_pdf(path: str) -> str:
    return pdf_extract_text(path) or ""

def extract_emails(text: str):
    return re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)

def extract_phone_numbers(text: str):
    matches = PHONE_REGEX.findall(text)
    # simple cleanup
    return [re.sub(r'\s+', ' ', m).strip() for m in matches]

def extract_name(text: str):
    # Use spaCy NER to find the first PERSON entity
    doc = nlp(text[:10000])  # limit size for performance
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    return None

def detect_skills(text: str, skills_list=None):
    if not skills_list:
        skills_list = DEFAULT_SKILLS
    lower = text.lower()
    found = []
    for s in skills_list:
        if s.lower() in lower:
            found.append(s)
    return found

def parse_resume(path: str, save_to: str = None) -> dict:
    """
    Parse a resume file (pdf or docx) and return dict with name, emails, phones, skills, raw_text.
    Optionally save parsed JSON to save_to path.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in [".doc", ".docx"]:
        text = _text_from_docx(path)
    else:
        text = _text_from_pdf(path)

    emails = extract_emails(text)
    phones = extract_phone_numbers(text)
    name = extract_name(text)
    skills = detect_skills(text)

    parsed = {
        "name": name,
        "emails": emails,
        "phones": phones,
        "skills": skills,
        "raw_text": text
    }

    if save_to:
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)

    return parsed
