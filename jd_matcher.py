# jd_matcher.py
from sentence_transformers import SentenceTransformer, util

# Model name (small & fast). The first run will download the model.
MODEL_NAME = "all-MiniLM-L6-v2"
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def similarity_score(text1: str, text2: str) -> dict:
    """
    Returns raw cosine similarity ([-1,1]) and normalized (0..1).
    """
    model = get_model()
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    sim = util.cos_sim(emb1, emb2).item()  # -1 .. 1
    normalized = (sim + 1.0) / 2.0  # 0 .. 1
    return {"cosine": float(sim), "score_0_1": float(normalized)}
