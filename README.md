# NLP Resume Scorer

An NLP-powered resume scoring tool that uses TF-IDF and semantic similarity to match resumes against job descriptions, with LLM-generated improvement suggestions.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Theory & How It Works](#theory--how-it-works)
  - [The Core Problem](#the-core-problem)
  - [TF-IDF (Lexical Similarity)](#tf-idf-lexical-similarity)
  - [Word Embeddings](#word-embeddings)
  - [Sentence Embeddings & Attention](#sentence-embeddings--attention)
  - [Cosine Similarity](#cosine-similarity)
- [Development Journey](#development-journey)
  - [v1: Initial Implementation](#v1-initial-implementation)
  - [v2: Weight Rebalancing](#v2-weight-rebalancing)
  - [v3: Keyword Category Matching](#v3-keyword-category-matching)
  - [v4: Education Matching](#v4-education-matching)
  - [v5: Technical Experience Weighting](#v5-final-weight-tuning)
- [Final Architecture](#final-architecture)
- [Limitations & Future Work](#limitations--future-work)

---

## Overview

Analyzes how well a resume matches a job description using NLP techniques:

1. **TF-IDF (Term Frequency-Inverse Document Frequency)** — Lexical matching based on keyword overlap
2. **Sentence Embeddings** — Semantic matching based on meaning similarity

The tool also uses Google's Gemini API to generate actionable suggestions and an optimized version of the resume.

## Features

- PDF resume parsing with automatic section detection
- Section-aware scoring (Skills, Experience, Education, Projects)
- Combined TF-IDF + semantic similarity scoring
- Direct keyword category matching with OR logic
- Education requirement verification
- LLM-powered improvement suggestions (Gemini 2.5 Flash)
- Optimized resume generation (Markdown + DOCX)

## Installation

```bash
git clone https://github.com/yourusername/resume-scorer.git
cd resume-scorer
pip install -r requirements.txt
```

Create a `.env` file with your Gemini API key:

```
GEMINI_API_KEY=your-api-key-here
```

## Usage

```bash
# With job description file
python main.py resume.pdf -j job_description.txt

# Paste job description interactively
python main.py resume.pdf

# Custom output directory
python main.py resume.pdf -j job.txt -o ./reports
```

**Output:**
- Console score breakdown
- Markdown report with suggestions
- Optimized resume (`.md` and `.docx`)

---

## Theory & How It Works

### The Core Problem

Given two pieces of text:
- Resume: "Built REST APIs using Python and Flask"
- Job description: "Experience with backend development and Python"

**How do we measure similarity?**

Two approaches:
1. **Lexical similarity** — Do they share the same words?
2. **Semantic similarity** — Do they mean the same thing?

For ATS's screenings TF-IDF may be sufficient for keyword checking but combined with semantic similarity, scoring is more representative of a human review of the resume against the job description.

---

### TF-IDF (Lexical Similarity)

#### Intuition

Not all words matter equally. "Python" is more informative than "with" or "the".

TF-IDF scores words by:
- **TF (Term Frequency):** How often does this word appear in this document?
- **IDF (Inverse Document Frequency):** How rare is this word across all documents?

#### The Math

**Term Frequency:**
```
TF(t, d) = count(t in d) / total_terms(d)
```

**Inverse Document Frequency:**
```
IDF(t) = log(N / df(t))

where:
  N = total number of documents
  df(t) = documents containing term t
```

**TF-IDF Score:**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

#### Example

Documents:
1. "python flask api"
2. "python backend development"

| Term | TF (Doc 1) | df | IDF | TF-IDF |
|------|------------|-----|-----|--------|
| python | 0.33 | 2 | 0 | 0 |
| flask | 0.33 | 1 | 0.69 | 0.23 |
| api | 0.33 | 1 | 0.69 | 0.23 |

"Python" appears in both documents → IDF = 0 → not discriminative.
"Flask" is unique to doc 1 → higher TF-IDF → more informative.

#### Vectorization

Each document becomes a vector:

```
vocabulary: [api, backend, development, flask, python]

doc1 = [0.23, 0.00, 0.00, 0.23, 0.00]
doc2 = [0.00, 0.23, 0.23, 0.00, 0.00]
```

#### Limitation

```
Resume: "Built REST APIs"
Job: "Backend web services experience"
```

TF-IDF score: **~0** (no shared words)

But REST APIs ARE backend web services. TF-IDF misses semantic equivalence entirely leading us to the next NLP method employed.

---

### Word Embeddings

#### Intuition

We can represent words as points in space where similar words cluster together.

```
king - man + woman ≈ queen
```

This geometric relationship only works if words have learned vector representations.

#### How It Works (Word2Vec)

A neural network trained on massive variety of text learns to predict surrounding words:

```
Sentence: "The cat sat on the mat"
Input: "cat" → Predict: ["the", "sat"]
Input: "sat" → Predict: ["cat", "on"]
```

After training, words appearing in similar contexts have similar vectors:

```
python → [0.2, -0.5, 0.8, 0.1, ...]
java   → [0.3, -0.4, 0.7, 0.2, ...]  ← close to python
banana → [0.9, 0.1, -0.3, 0.6, ...]  ← far from python
```

#### Why It Works

Words in similar contexts get pulled together during training:
- "I program in **Python**"
- "I program in **Java**"

Python and Java share contexts → similar vectors.

---

### Sentence Embeddings & Attention

#### The Problem

How do we combine word vectors into a sentence vector?

**Naive approach:** Average all word vectors

```
"dog bites man" → average(dog, bites, man)
"man bites dog" → average(man, bites, dog)
```

This averaging of vectors gives us the same result but these 2 sentences have very different meanings. As a result, a simple average eliminates too much context to be effective.

#### Solution: Transformers with Attention -- (This project does not directly deal with this but it is underlying science behind the miniLM used)

The attention mechanism lets each word "look at" all other words to understand context:

```
"I withdrew money from the bank"  → bank = financial institution
"I sat by the river bank"         → bank = riverbank
```

**Attention Formula:**

```
Attention(Q, K, V) = softmax(QK^T / √d) × V

where:
  Q = Query (what am I looking for?)
  K = Key (what do I contain?)
  V = Value (what do I output?)
  d = dimension (scaling factor)
```

For each word:
1. Compare to all other words (QK^T)
2. Normalize relevance scores (softmax)
3. Weighted sum of values (× V)

#### Sentence Transformers

Architecture:

```
Input: "Built REST APIs using Python"
                ↓
         [Tokenization]
                ↓
    [Transformer Layers × 6]
         (with attention)
                ↓
           [Pooling]
                ↓
Output: [0.12, -0.34, 0.56, ...] (384 dims)
```

I used the **all-MiniLM-L6-v2**:
- 6 transformer layers
- 384-dimensional output
- Trained on 1B+ sentence pairs
- Optimized for semantic similarity

---

### Cosine Similarity

#### The Problem

We have two vectors. How similar are they?

**Euclidean distance** is affected by magnitude — longer documents have larger vectors.

**Cosine similarity** measures the angle between vectors, ignoring magnitude:

```
cos(θ) = (A · B) / (||A|| × ||B||)

where:
  A · B = dot product = Σ(aᵢ × bᵢ)
  ||A|| = magnitude = √Σ(aᵢ²)
```

#### Visual Intuition

<img width="1393" height="530" alt="image" src="https://github.com/user-attachments/assets/ba4b7aeb-3f66-4455-af47-57ca38d1f08f" />

#### Range

| Angle | Cosine | Meaning |
|-------|--------|---------|
| 0° | 1.0 | Identical |
| 90° | 0.0 | Unrelated |
| 180° | -1.0 | Opposite |

In practice, text similarity typically falls between 0.3–0.9.

---

## Development Journey

### v1: Initial Implementation

**Initial weights:**
- TF-IDF: 40%
- Semantic: 60%

**Section weights:**
| Comparison | Weight |
|------------|--------|
| skills vs requirements | 0.35 |
| experience vs responsibilities | 0.20 |
| experience vs requirements | 0.15 |
| education vs requirements | 0.15 |
| projects vs responsibilities | 0.15 |

**Test result:** 24% score

**Problem:** A well-qualified candidate (Computer Engineering degree, Python/TypeScript, real engineering experience) scored too low for an internship requiring exactly those qualifications.

**Analysis:** The semantic model compared technical skills against prose-heavy job requirements ("Eagerness to learn", "Genuine passion for Company mission"). Domain mismatch (fintech resume vs creator platform job) tanked similarity scores despite transferable skills.

---

### v2: Weight Rebalancing

**Changes:**
- TF-IDF: 40% → 25% (domain keywords matter less)
- Semantic: 60% → 75%
- Skills weight: 0.35 → 0.45 (most important for internships)
- Experience weight: 0.35 → 0.25

**Added:** Technical term extraction to boost job requirement matching

```python
def extract_technical_terms(text: str) -> str:
    """Extract tech terms for better skills matching."""
    patterns = [
        r'\b(python|javascript|typescript|...)\b',
        r'\b(react|node|django|flask|...)\b',
        # ... more patterns
    ]
    # Append found terms to original text
```

**Test result:** 27% → 31%

**Problem:** Still too low. Keyword matching was counting misses incorrectly.

---

### v3: Keyword Category Matching

**Discovery:** Job description said "proficiency in **one or more** of Python, Swift, Kotlin, TypeScript"

Original logic:
```
Job wants: [python, typescript, swift, kotlin]
Resume has: [python, typescript]
Match: 2/4 = 50%
```

This is wrong! Having ANY of the listed languages should be 100% for that category.

**Fix:** Category-based matching with OR logic

```python
keyword_categories = {
    "languages": ["python", "typescript", "swift", "kotlin", ...],
    "frontend": ["react", "angular", "vue", ...],
    "backend": ["node", "flask", "django", ...],
    "database": ["sql", "postgresql", "mongodb", ...],
    "devops": ["docker", "kubernetes", "aws", ...],
}

# Has ANY keyword in category = full credit for that category
```

**New scoring:**
```
Final = (base × 0.70) + (keyword × 0.30)
```

**Test result:** 31% → 46%

---

### v4: Education Matching

**Observation:** Semantic similarity poorly handles binary requirements like "pursuing a Bachelor's degree."

**Fix:** Direct education requirement check

```python
def education_match(resume_edu: str, job_req: str) -> float:
    wants_degree = any(term in job_req.lower() 
                       for term in ["bachelor", "master", "degree"])
    has_degree = any(term in resume_edu.lower() 
                     for term in ["bachelor", "university", "b.s."])
    return 1.0 if (not wants_degree or has_degree) else 0.0
```

**Final scoring formula:**
```
Final = (base × 0.60) + (keyword × 0.25) + (education × 0.15)
```

**Final result:** 46% for untailored resume (appropriate — strong technical match but no domain tailoring) ---> Benchmarked using mainstream LLM's and scoring was similar to what the LLM's thought.

---

### v5: Final Weight Tuning
**Testing**: Ran against a healthcare company (Garner) full-stack internship.

**Problem**: Score was 56% despite near-perfect technical match (React, Python, Node, Docker, AWS all present). Domain mismatch was penalizing too heavily.

**Fix**: Boosted keyword matching weight further:

```
pythonfinal_score = (base_score * 0.50) + (keyword_score * 0.35) + (edu_score * 0.15)
```

**Result**: 56% → 63.5%

This better reflects reality: for internships, technical skills matter more than domain experience.

---

## Final Architecture

```
Resume PDF → Extract Text → Split Sections
                                ↓
Job Text → Split Sections ──────┤
                                ↓
         ┌──────────────────────┴──────────────────────┐
         ↓                                             ↓
    TF-IDF Vectors                          Sentence Embeddings
         ↓                                             ↓
    Cosine Similarity                         Cosine Similarity
         ↓                                             ↓
       (25%)                                         (75%)
         └──────────────────┬──────────────────────────┘
                            ↓
                   Section Scores (60%)
                            │
         ┌──────────────────┼──────────────────┐
         ↓                  ↓                  ↓
   Keyword Match (25%)  Education (15%)   Gemini API
         │                  │                  │
         └────────┬─────────┘                  ↓
                  ↓                      Suggestions +
            Final Score                Optimized Resume
```

**Files:**
```
resume_scorer/
├── main.py           # CLI entry point
├── parser.py         # PDF extraction + section splitting
├── scorers.py        # TF-IDF, semantic, keyword, education scoring
├── suggestions.py    # Gemini API integration
├── report.py         # Markdown + DOCX generation
└── requirements.txt
```

---

## Limitations & Future Work

### Current Limitations

1. **Section detection is regex-based** — fails on non-standard resume formats
2. **Binary logic gaps** — can't parse "3+ years experience" requirements
3. **Training data bias** — sentence transformer reflects biases in training corpus
4. **No context window** — treats each section independently
5. **ATS simulation incomplete** — real ATS systems have proprietary algorithms

### Future Improvements

- [ ] Add `--verbose` flag for debug output
- [ ] Batch scoring for multiple job descriptions
- [ ] ATS keyword density analysis
- [ ] PDF report export
- [ ] Fine-tune sentence transformer on resume/job pairs
- [ ] Support for LinkedIn profile input
- [ ] Browser extension for one-click scoring

---

- [Sentence Transformers](https://www.sbert.net/) for the embedding model
- [Google Gemini](https://ai.google.dev/) for LLM suggestions
- [scikit-learn](https://scikit-learn.org/) for TF-IDF implementation
