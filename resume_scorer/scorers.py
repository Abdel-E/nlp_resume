# scorers.py
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Load model once at module level
_model = None


def get_embedding_model():
    """Lazy load the embedding model."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def tfidf_score(text1: str, text2: str) -> float:
    """Calculate TF-IDF cosine similarity between two texts."""
    if not text1.strip() or not text2.strip():
        return 0.0
    
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(similarity)
    except ValueError:
        # Empty vocabulary (no valid tokens)
        return 0.0


def semantic_score(text1: str, text2: str) -> float:
    """Calculate semantic similarity using sentence embeddings."""
    if not text1.strip() or not text2.strip():
        return 0.0
    
    model = get_embedding_model()
    embeddings = model.encode([text1, text2], convert_to_tensor=True)
    
    similarity = torch.nn.functional.cosine_similarity(
        embeddings[0].unsqueeze(0),
        embeddings[1].unsqueeze(0)
    )
    return float(similarity.item())


def combined_score(text1: str, text2: str, tfidf_weight: float = 0.3) -> dict:
    """Calculate combined TF-IDF and semantic score."""
    tfidf = tfidf_score(text1, text2)
    semantic = semantic_score(text1, text2)
    combined = (tfidf_weight * tfidf) + ((1 - tfidf_weight) * semantic)
    
    return {
        "tfidf": round(tfidf, 4),
        "semantic": round(semantic, 4),
        "combined": round(combined, 4),
    }


# Section comparison mapping
# (resume_section, job_section, weight)
SECTION_WEIGHTS = [
    ("skills", "requirements", 0.35),
    ("experience", "responsibilities", 0.20),
    ("experience", "requirements", 0.15),
    ("education", "requirements", 0.15),
    ("projects", "responsibilities", 0.15),
]


def score_sections(resume_sections: dict, job_sections: dict) -> dict:
    """Score resume against job description by section."""
    section_scores = []
    total_weight = 0.0
    weighted_sum = 0.0
    
    for resume_key, job_key, weight in SECTION_WEIGHTS:
        resume_text = resume_sections.get(resume_key, "")
        job_text = job_sections.get(job_key, "")
        
        if resume_text and job_text:
            scores = combined_score(resume_text, job_text)
            section_scores.append({
                "comparison": f"{resume_key} vs {job_key}",
                "weight": weight,
                **scores,
            })
            weighted_sum += scores["combined"] * weight
            total_weight += weight
        else:
            section_scores.append({
                "comparison": f"{resume_key} vs {job_key}",
                "weight": weight,
                "tfidf": 0.0,
                "semantic": 0.0,
                "combined": 0.0,
                "note": "missing section",
            })
    
    # Normalize if not all sections present
    final_score = weighted_sum / total_weight if total_weight > 0 else 0.0
    
    return {
        "final_score": round(final_score * 100, 2),  # as percentage
        "section_scores": section_scores,
    }
