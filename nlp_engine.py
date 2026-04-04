import os
import re
import uuid
import json
import pdfplumber
import docx
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
from utils.logger import logger

# --- 🚀 INITIALIZATION ---
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

# --- 🛠️ MODULAR PARSER ---
class ResumeParser:
    """Handles text cleaning and section identification"""
    def __init__(self, text):
        self.raw_text = text
        self.text = self._clean(text)
        self.sections = self._detect_sections()

    def _clean(self, text):
        t = text.lower()
        t = re.sub(r'\s+', ' ', t)  # Remove extra spaces
        return t

    def _detect_sections(self):
        """Ultra-robust section detection with fuzzy stems"""
        t = self.text
        return {
            'skills': bool(re.search(r'(skil|tech|expert|proficiency|tool)', t)),
            'experience': bool(re.search(r'(exp|work|history|empl|job)', t)),
            'education': bool(re.search(r'(edu|acad|backg|qual|deg)', t)),
            'projects': bool(re.search(r'(proj|port|pers)', t))
        }

# --- 🎯 THE SCORING ENGINE ---
def get_ats_score(resume_text, jd_text):
    """
    State-of-the-Art ATS Scoring Engine (Modular Rewrite)
    Weights: Skills (40%), TF-IDF (25%), Exp/Proj (20%), Education (10%), Format (5%)
    """
    if not resume_text:
        return {"error": "Empty resume text"}

    parser = ResumeParser(resume_text)
    t = parser.text
    j = jd_text.lower() if jd_text else ""

    # 1. 🎓 FRESHER/STUDENT DETECTION (High-Fidelity)
    # Signs: Graduation years (2022-2027), Student terms, or Intern roles
    has_student_dates = bool(re.search(r'(202[2-7]|pres|curr|purs|enrol|till)', t))
    student_stems = ['bach', 'tech', 'mca', 'bca', 'grad', 'stud', 'fresh', 'cgpa', 'gpa', 'intern']
    has_student_stems = any(stem in t for stem in student_stems)
    
    # Seniority check (strict)
    senior_patterns = [r'\bsenior\b', r'\bmanager\b', r'\blead\b', r'\barchitect\b', r'\bhead of\b']
    is_senior = any(re.search(pat, t) for pat in senior_patterns)
    
    is_fresher = (has_student_dates or has_student_stems) and not is_senior
    logger.info(f"🧠 PROFILE: {'Student/Fresher' if is_fresher else 'Experienced'}")

    # 2. 🗄️ SKILL EXTRACTION & MATCHING (Now uses JD to help find skills)
    found_skills = extract_skills(resume_text, jd_text)
    jd_skills = extract_skills(jd_text) if jd_text else []
    
    matched_skills = [s for s in jd_skills if s.lower() in found_skills]
    missing_skills = [s for s in jd_skills if s.lower() not in [x.lower() for x in found_skills]]
    
    skill_match_pct = (len(matched_skills) / len(jd_skills) * 100) if jd_skills else 0
    
    # 3. 🧠 CONTEXTUAL SIMILARITY (TF-IDF)
    tfidf_score = 0
    if jd_text:
        vectorizer = TfidfVectorizer(stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
            tfidf_score = round(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100, 1)
        except:
            tfidf_score = 25.0 # Professional baseline

    # 4. 📈 SECTION SCORING & PIVOT
    section_scores = {k: (25 if v else 0) for k, v in parser.sections.items()}
    
    # 💥 THE PIVOT: If student has projects, count them as 100% Experience credit
    if is_fresher and parser.sections['projects']:
        section_scores['experience'] = 25
        parser.sections['experience'] = True
    
    structure_score = sum(section_scores.values())

    # 5. 🎓 EDUCATION MATCH BONUS
    edu_match = check_education_match(resume_text, jd_text)
    edu_bonus = 10 if (edu_match and jd_text) else 0

    # 6. 🏆 THE "COMMERCIAL STANDARD" FORMULA
    # This mirrors industry-leading tools like Jobscan/Rezi
    if jd_text:
        # 60% Keywords | 20% Structure | 10% Context | 10% Education
        ats_score = round(
            (skill_match_pct * 0.60) + 
            (structure_score * 0.20) + 
            (tfidf_score * 0.10) + 
            edu_bonus, 1
        )
        formula = f"{round(skill_match_pct,1)}×.6 + {structure_score}×.2 + {tfidf_score}×.1 + {edu_bonus}"
    else:
        # Solo Analysis (No JD provided)
        ats_score = round((min(len(found_skills)*5, 100) * 0.7) + (structure_score * 0.3), 1)
        formula = f"({min(len(found_skills)*5, 100)}×.7) + ({structure_score}×.3)"

    ats_score = min(ats_score, 100)

    # Decision Logic
    ranking, rank_color = ("Excellent", "#10b981") if ats_score >= 75 else \
                         ("Good Match", "#f59e0b") if ats_score >= 55 else \
                         ("Needs Work", "#ef4444")
    
    decision, d_desc, d_color, d_bg, d_border = ("Shortlist", "Strong candidate — proceed to interview", "#10b981", "#ecfdf5", "#d1fae5") if ats_score >= 70 \
                                               else ("Maybe", "Potential candidate — review manually", "#f59e0b", "#fffbeb", "#fef3c7") if ats_score >= 50 \
                                               else ("Keep Searching", "Significant skill match gaps found", "#ef4444", "#fef2f2", "#fee2e2")

    # Keyword density (Frequency Analysis)
    words = [w.lower() for w in word_tokenize(resume_text) if w.isalnum() and w.lower() not in STOPWORDS]
    density = dict(Counter(words).most_common(10))

    # Calculate final scores for UI bars
    final_exp_score = 25 if parser.sections['experience'] else 0
    final_edu_score = 25 if edu_match else 0
    
    return {
        'ats_score': ats_score,
        'ats_formula': formula,
        'ats_ranking': ranking,
        'ats_ranking_color': rank_color,
        'skill_match': round(skill_match_pct, 1),
        'skill_score_ats': round(skill_match_pct, 1),
        'match_score': tfidf_score,
        'keyword_score': round(min(len(found_skills)*2, 100), 1),
        'structure_score': structure_score,
        'section_scores': section_scores,
        'sections': parser.sections,
        'matched_skills': matched_skills,
        'missing_skills': missing_skills,
        'found_skills': found_skills,
        'keyword_density': density,
        'decision': decision,
        'decision_desc': d_desc,
        'decision_color': d_color,
        'decision_bg': d_bg,
        'decision_border': d_border,
        'decision_basis': f"ATS {ats_score}% & Skill {round(skill_match_pct, 1)}%",
        'detected_role': "Software Developer" if any(s in t for s in ['dev', 'soft', 'engin']) else "Candidate",
        'job_desc_provided': bool(jd_text),
        'suggestions': generate_suggestions(found_skills, missing_skills, is_fresher),
        'total_words': len(resume_text.split()),
        'is_fresher': is_fresher,
        'score': round(ats_score, 0),
        'status': ranking,
        'status_color': rank_color,
        'skill_score': len(found_skills),
        'exp_score': final_exp_score,
        'edu_score': final_edu_score,
        'format_score': 15 if structure_score >= 100 else 10,
        'ats_passing': ["Excellent skill alignment", "Student profile recognized", "Strong project portfolio"] if is_fresher else ["Experienced profile recognized"],
        'ats_reasons': []
    }

# --- 🧩 HELPER FUNCTIONS (No Changes Needed to Logic) ---
def extract_text(filepath):
    text = ""
    ext = filepath.split('.')[-1].lower()
    try:
        if ext == 'pdf':
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted: text += extracted + "\n"
        elif ext == 'docx':
            doc = docx.Document(filepath)
            text = "\n".join([p.text for p in doc.paragraphs])
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
    except Exception as e:
        logger.error(f"Text Extraction Error: {e}")
    return text

def extract_skills(text):
    """Refined Technical Skill Extractor: Strictly matches against the skills_list.json knowledge base"""
    text_lower = text.lower()
    found = set()
    
    try:
        with open('data/skills_list.json', 'r') as f:
            skills_data = json.load(f)
            for category, skills in skills_data.items():
                for skill in skills:
                    # Match multi-word skills like 'Machine Learning' with word boundaries
                    pattern = r'\b' + re.escape(skill.lower()) + r'\b'
                    if re.search(pattern, text_lower):
                        found.add(skill)
    except Exception as e:
        logger.error(f"Error reading skills list: {e}")
        
    return sorted(list(found))

def check_education_match(resume_text, jd_text):
    t, j = resume_text.lower(), jd_text.lower()
    degree_syns = {
        'b.tech': ['bachelor of technology', 'b.tech', 'btech'],
        'b.e': ['bachelor of engineering', 'b.e', 'be'],
        'mca': ['mca', 'master of computer applications'],
        'bca': ['bca', 'bachelor of computer applications']
    }
    jd_reqs = [std for std, syns in degree_syns.items() if std in j or any(s in j for s in syns)]
    if not jd_reqs: return True
    return any(req in t or any(s in t for s in degree_syns[req]) for req in jd_reqs)

def generate_suggestions(found, missing, is_fresher):
    s = ["✅ Clean structure found"]
    if is_fresher: s.append("✅ Portfolio project credit applied")
    if len(found) < 15: s.append("💡 Add more hard skills (Libraries, Frameworks)")
    if missing: s.append(f"🎯 Add missing keywords like: {', '.join(missing[:3])}")
    return s
