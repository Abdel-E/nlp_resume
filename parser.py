# parser.py
import fitz  # pymupdf
import re
from pathlib import Path

# Section patterns - order matters, more specific first
RESUME_SECTIONS = {
    "skills": r"(technical\s+)?skills|core\s+competencies|technologies",
    "experience": r"(work\s+|professional\s+)?experience|employment(\s+history)?",
    "education": r"education|academic(\s+background)?",
    "projects": r"(personal\s+|academic\s+)?projects",
    "summary": r"(professional\s+)?summary|objective|about(\s+me)?|profile",
    "certifications": r"certifications?|licenses?",
}

JOB_SECTIONS = {
    "requirements": r"qualifications?|requirements?|about\s+you|who\s+you\s+are|competenc(y|ies)|what\s+we.*(look|need)|must\s+have|looking\s+for",
    "responsibilities": r"responsibilit(y|ies)|duties|what\s+you.*(do|will)|the\s+role|about\s+the\s+role|day\s+in\s+the\s+life|in\s+this\s+role",
    "preferred": r"preferred|nice\s+to\s+have|bonus|desired|additional|\bplus\b",
}


def extract_pdf_text(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text")
    doc.close()
    return text


def split_into_sections(text: str, section_patterns: dict) -> dict:
    """Split text into sections based on header patterns."""
    sections = {key: "" for key in section_patterns}
    sections["other"] = ""  # Catch-all for unmatched content
    
    lines = text.split("\n")
    current_section = "other"
    
    for line in lines:
        stripped = line.strip()
        
        # Skip empty lines but preserve them in content
        if not stripped:
            sections[current_section] += "\n"
            continue
        
        # Check if this line is a section header
        # Headers are typically short (< 50 chars) and match patterns
        if len(stripped) < 50:
            clean_line = re.sub(r"[:\-–—]", "", stripped).strip().lower()
            
            for section_name, pattern in section_patterns.items():
                if re.search(pattern, clean_line, re.IGNORECASE):
                    current_section = section_name
                    break
            else:
                # Not a header, add to current section
                sections[current_section] += line + "\n"
        else:
            sections[current_section] += line + "\n"
    
    # Clean up: strip whitespace from each section
    return {k: v.strip() for k, v in sections.items()}


def parse_resume(pdf_path: str) -> dict:
    """Extract and split resume into sections."""
    text = extract_pdf_text(pdf_path)
    return split_into_sections(text, RESUME_SECTIONS)


def parse_job_description(text: str) -> dict:
    """Split job description into sections."""
    return split_into_sections(text, JOB_SECTIONS)
