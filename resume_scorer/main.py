# main.py
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from parser import parse_resume, parse_job_description
from scorers import score_sections
from suggestions import configure_gemini, generate_suggestions
from report import generate_report
from suggestions import configure_gemini, generate_suggestions, generate_optimized_resume
from report import generate_report, save_optimized_resume


def get_job_description(job_path: str = None) -> str:
    """Get job description from file or stdin."""
    if job_path:
        path = Path(job_path)
        if not path.exists():
            print(f"Error: Job description file not found: {job_path}")
            sys.exit(1)
        return path.read_text()
    
    print("\nPaste the job description below.")
    print("When done, press Enter twice then Ctrl+D (Unix) or Ctrl+Z (Windows):\n")
    
    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass
    
    return "\n".join(lines)


def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(
        description="Score a resume against a job description"
    )
    parser.add_argument("resume", help="Path to resume PDF")
    parser.add_argument("-j", "--job", help="Path to job description text file (optional)")
    parser.add_argument("-o", "--output", default=".", help="Output directory for report")
    
    args = parser.parse_args()
    
    # Validate resume path
    if not Path(args.resume).exists():
        print(f"Error: Resume not found: {args.resume}")
        sys.exit(1)
    
    print(f"📄 Parsing resume: {args.resume}")
    resume_sections = parse_resume(args.resume)
    
    # Get and parse job description
    job_text = get_job_description(args.job)
    if not job_text.strip():
        print("Error: Empty job description")
        sys.exit(1)
    
    print("📋 Parsing job description...")
    job_sections = parse_job_description(job_text)
    
    print("🔍 Scoring sections...")
    score_results = score_sections(resume_sections, job_sections)
    
    print(f"\n{'='*50}")
    print(f"  OVERALL SCORE: {score_results['final_score']}%")
    print(f"{'='*50}\n")
    
    print("Section scores:")
    for s in score_results['section_scores']:
        note = f" ({s['note']})" if s.get('note') else ""
        print(f"  • {s['comparison']}: {s['combined']*100:.1f}%{note}")
    
    print("\n🤖 Generating suggestions with Gemini...")
    try:
        client = configure_gemini()
        suggestions = generate_suggestions(resume_sections, job_sections, score_results, client)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Gemini API error: {e}")
        suggestions = "*Suggestions unavailable - API error*"

    print("📄 Generating optimized resume...")
    try:
        optimized_resume = generate_optimized_resume(resume_sections, job_sections, client)
    except Exception as e:
        print(f"Resume generation error: {e}")
        optimized_resume = None
    
    print("📝 Generating report...")
    report_path = generate_report(args.resume, score_results, suggestions, args.output)
    
    if optimized_resume:
        resume_paths = save_optimized_resume(optimized_resume, args.resume, args.output)
        print(f"\n✅ Done!")
        print(f"   Report: {report_path}")
        print(f"   Optimized Resume (MD):   {resume_paths['markdown']}")
        print(f"   Optimized Resume (DOCX): {resume_paths['docx']}")
    else:
        print(f"\n✅ Done! Report saved to: {report_path}")


if __name__ == "__main__":
    main()
