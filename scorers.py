# scorers.py
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re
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


def combined_score(text1: str, text2: str, tfidf_weight: float = 0.25) -> dict:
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
    ("skills", "requirements", 0.45),
    ("experience", "responsibilities", 0.15),
    ("experience", "requirements", 0.10),
    ("education", "requirements", 0.15),
    ("projects", "responsibilities", 0.15),
]

def education_match(resume_edu: str, job_req: str) -> float:
    """Check if education requirement is met."""
    job_lower = job_req.lower()
    resume_lower = resume_edu.lower()
    
    # Check if job requires degree
    wants_degree = any(term in job_lower for term in ["bachelor", "master", "degree", "pursuing"])
    
    if not wants_degree:
        return 1.0
    
    # Check if resume has it
    has_degree = any(term in resume_lower for term in ["bachelor", "master", "b.s.", "b.a.", "m.s.", "university", "college"])
    
    return 1.0 if has_degree else 0.0


def score_sections(resume_sections: dict, job_sections: dict) -> dict:
    """Score resume against job description by section."""
    section_scores = []
    total_weight = 0.0
    weighted_sum = 0.0
    
    for resume_key, job_key, weight in SECTION_WEIGHTS:
        resume_text = resume_sections.get(resume_key, "")
        job_text = job_sections.get(job_key, "")
        
        # Boost technical term matching for skills comparison
        if resume_key == "skills":
            job_text = extract_technical_terms(job_text)
        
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
    base_score = weighted_sum / total_weight if total_weight > 0 else 0.0
    
    # Keyword bonus
    keyword_score = keyword_match_score(
        resume_sections.get("skills", ""),
        job_sections.get("requirements", "")
    )
    
    # Education bonus
    edu_score = education_match(
        resume_sections.get("education", ""),
        job_sections.get("requirements", "")
    )
    
    # Final score: base + keyword bonus + education bonus
    final_score = (base_score * 0.60) + (keyword_score * 0.25) + (edu_score * 0.15)
    
    return {
        "final_score": round(final_score * 100, 2),
        "base_score": round(base_score * 100, 2),
        "keyword_bonus": round(keyword_score * 100, 2),
        "education_bonus": round(edu_score * 100, 2),
        "section_scores": section_scores,
    }

def keyword_match_score(resume_skills: str, job_requirements: str) -> float:
    """Check for direct keyword matches on languages/frameworks."""
    
    # Group by category - meeting ANY in a category = full credit for that category
    keyword_categories = {
        "languages": ["python", "javascript", "typescript", "swift", "kotlin", "java", "go", "rust"],
        "frontend": ["react", "angular", "vue", "html", "css"],
        "backend": ["node", "flask", "django", "spring"],
        "database": ["sql", "postgresql", "mysql", "mongodb"],
        "devops": ["docker", "kubernetes", "aws", "gcp", "git"],
    }
    
    resume_lower = resume_skills.lower()
    job_lower = job_requirements.lower()
    
    category_scores = []
    
    for category, keywords in keyword_categories.items():
        job_wants = [kw for kw in keywords if kw in job_lower]
        
        if not job_wants:
            continue  # Job doesn't mention this category
        
        # Has ANY of the wanted keywords = full credit for category
        has_any = any(kw in resume_lower for kw in job_wants)
        category_scores.append(1.0 if has_any else 0.0)
        
        # DEBUG
        resume_has = [kw for kw in job_wants if kw in resume_lower]
        print(f"[DEBUG] {category}: job wants {job_wants}, resume has {resume_has} → {'✓' if has_any else '✗'}")
    
    if not category_scores:
        return 1.0
    
    return sum(category_scores) / len(category_scores)

def extract_technical_terms(text: str) -> str:
    """Extract likely technical terms from text for better matching."""
    
    technical_patterns = [
        r'\b(python|javascript|typescript|swift|kotlin|java|go|rust|ruby|php|c\+\+|c#)\b',
        r'\b(react|angular|vue|node\.?js|django|flask|spring|rails)\b',
        r'\b(sql|postgresql|mysql|mongodb|redis|dynamodb)\b',
        r'\b(docker|kubernetes|aws|gcp|azure|git|ci/cd)\b',
        r'\b(api|rest|graphql|microservices|backend|frontend|full.?stack)\b',
        r'\b(data\s+structures?|algorithms?|computer\s+science)\b',
        r'\b(machine\s+learning|deep\s+learning|ai|ml)\b',
    ]
    
    found_terms = []
    text_lower = text.lower()
    
    for pattern in technical_patterns:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        found_terms.extend(matches)
    
    # Also keep the original text but return both
    if found_terms:
        return text + " " + " ".join(found_terms)
    return text