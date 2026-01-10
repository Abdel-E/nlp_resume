# suggestions.py
from google import genai
import os


def configure_gemini(api_key: str = None) -> genai.Client:
    """Configure Gemini API with key."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY not set. Pass api_key or set environment variable.")
    return genai.Client(api_key=key)


def generate_suggestions(
    resume_sections: dict,
    job_sections: dict,
    score_results: dict,
    client: genai.Client = None,
) -> str:
    """Generate resume improvement suggestions using Gemini."""
    
    if client is None:
        client = configure_gemini()
    
    prompt = f"""You are an expert resume reviewer. Analyze this resume against the job description and provide specific, actionable suggestions.

## SCORING RESULTS
Overall Match Score: {score_results['final_score']}%

Section Breakdown:
{_format_section_scores(score_results['section_scores'])}

## RESUME CONTENT

### Skills
{resume_sections.get('skills', 'Not provided')}

### Experience
{resume_sections.get('experience', 'Not provided')}

### Education
{resume_sections.get('education', 'Not provided')}

### Projects
{resume_sections.get('projects', 'Not provided')}

### Summary
{resume_sections.get('summary', 'Not provided')}

## JOB DESCRIPTION

### Requirements
{job_sections.get('requirements', 'Not provided')}

### Responsibilities
{job_sections.get('responsibilities', 'Not provided')}

### Preferred Qualifications
{job_sections.get('preferred', 'Not provided')}

## YOUR TASK
Provide 5-7 specific suggestions to improve this resume's match with the job. Focus on:
1. Missing keywords that should be added
2. Skills gaps to address
3. Experience bullet points that could be reworded
4. Sections that need strengthening
5. Quick wins that would boost the score

Be specific - reference actual content from both the resume and job description.
Format each suggestion with a clear action item.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    return response.text


def _format_section_scores(section_scores: list) -> str:
    """Format section scores for the prompt."""
    lines = []
    for s in section_scores:
        note = f" ({s['note']})" if s.get('note') else ""
        lines.append(
            f"- {s['comparison']}: {s['combined']*100:.1f}% "
            f"(TF-IDF: {s['tfidf']*100:.1f}%, Semantic: {s['semantic']*100:.1f}%){note}"
        )
    return "\n".join(lines)

def generate_optimized_resume(
    resume_sections: dict,
    job_sections: dict,
    client: genai.Client = None,
) -> str:
    """Generate an optimized resume tailored to the job description."""
    
    if client is None:
        client = configure_gemini()
    
    prompt = f"""You are an expert resume writer. Rewrite this resume to be optimized for the target job description.

## CURRENT RESUME

### Skills
{resume_sections.get('skills', 'Not provided')}

### Experience
{resume_sections.get('experience', 'Not provided')}

### Education
{resume_sections.get('education', 'Not provided')}

### Projects
{resume_sections.get('projects', 'Not provided')}

### Summary
{resume_sections.get('summary', 'Not provided')}

## TARGET JOB DESCRIPTION

### Requirements
{job_sections.get('requirements', 'Not provided')}

### Responsibilities
{job_sections.get('responsibilities', 'Not provided')}

### Preferred Qualifications
{job_sections.get('preferred', 'Not provided')}

## YOUR TASK
Rewrite the resume to maximize match with this job. You must:

1. Keep all factual information accurate (dates, company names, schools, etc.)
2. Reword bullet points to incorporate relevant keywords from the job description
3. Reorder skills to prioritize those mentioned in the job
4. Add a tailored Summary/Objective section if missing
5. Quantify achievements where possible
6. Remove or de-emphasize irrelevant experience

Output the resume in this exact markdown format:

# [Name]

## Summary
[2-3 sentence tailored summary]

## Technical Skills
[Skills organized by relevance to the job]

## Experience
### [Job Title] | [Company] | [Dates]
- [Bullet point]
- [Bullet point]

## Projects
### [Project Name] | [Technologies]
- [Bullet point]

## Education
### [Degree] | [School] | [Date]
[Any relevant details]

Only output the resume, no explanations or commentary.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    return response.text