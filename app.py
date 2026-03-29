from flask import Flask, render_template, request, redirect
import os
import re
import uuid
import json
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import pdfplumber
    USE_PDFPLUMBER = True
except:
    USE_PDFPLUMBER = False

from docx import Document

nltk.download('punkt',     quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # FIX 8: auto-create uploads folder
temp_results = {}

# ── SYNONYM MAP ───────────────────────────────
# Maps variant forms → canonical skill name
# Sorted longest-first to prevent partial replacements
SKILL_SYNONYMS = {
    'natural language processing': 'nlp',
    'natural-language-processing': 'nlp',
    'long short-term memory':      'lstm',
    'large language models':       'llm',
    'large language model':        'llm',
    'generative ai':               'llm',
    'microsoft azure':             'azure',
    'google cloud platform':       'gcp',
    'amazon web services':         'aws',
    # Removed no-op: 'object oriented programming': 'object oriented programming'
    'team collaboration':          'communication',
    'version control':             'git',
    'data structure':              'data structures',
    'neural networks':             'deep learning',
    'neural network':              'deep learning',
    'scikit learn':                'scikit-learn',
    'google cloud':                'gcp',
    'restful api':                 'rest api',
    'fast api':                    'fastapi',
    'node.js':                     'nodejs',
    'react.js':                    'react',
    'postgres':                    'postgresql',
    'github':                      'git',
    'gitlab':                      'git',
    'nosql':                       'mongodb',
    'sklearn':                     'scikit-learn',
    'restful':                     'rest api',
    'bert':                        'deep learning',
    # Removed 'llm': 'deep learning' — broke the chain chatgpt→llm→deep learning
    # 'llm' now stays as 'llm' and is its own detectable skill in ALL_SKILLS
    'oops':                        'object oriented programming',
    'oop':                         'object oriented programming',
    'dsa':                         'data structures',
    'rest':                        'rest api',
    'dl':                          'deep learning',
    'ml':                          'machine learning',
    'js':                          'javascript',
    # AI/LLM synonyms — all resolve to 'llm', not 'deep learning'
    'chatgpt':                     'llm',
    'vector database':             'faiss',
    'vector db':                   'faiss',
    'vector databases':            'faiss',
    # Removed 'api'/'apis' — too aggressive, corrupts FastAPI / OpenAI API
    # Cloud without a specific provider — map to generic 'cloud', not 'aws'
    'cloud computing':             'cloud',
}

# ── IMPLICIT SKILL INFERENCE ──────────────────
# If resume contains trigger → infer related skills
SKILL_INFERENCE = {
    'lstm':          ['deep learning'],
    'rnn':           ['deep learning'],
    'cnn':           ['deep learning', 'computer vision'],
    'transformer':   ['deep learning', 'nlp'],
    'bert':          ['deep learning', 'nlp'],
    'tfidf':         ['nlp', 'machine learning'],
    'tf-idf':        ['nlp', 'machine learning'],
    'word2vec':      ['nlp', 'deep learning'],
    'embedding':     ['nlp', 'deep learning'],
    'neural':        ['deep learning'],
    'random forest': ['machine learning'],
    'xgboost':       ['machine learning'],
    'classification':['machine learning'],
    'regression':    ['machine learning'],
    'clustering':    ['machine learning'],
    # AI tool inference — boosts role detection
    'faiss':         ['deep learning', 'nlp'],
    'pinecone':      ['deep learning', 'nlp'],
    'chatgpt':       ['deep learning', 'nlp'],
    'tensorflow':    ['deep learning'],
    'pytorch':       ['deep learning'],
    'keras':         ['deep learning'],
    'gemini':        ['deep learning', 'nlp'],
    'langchain':     ['deep learning', 'nlp'],
    'huggingface':   ['deep learning', 'nlp'],
    'openai':        ['deep learning', 'nlp'],
    'mllib':         ['machine learning', 'spark'],
}

# ── SKILLS DATABASE ───────────────────────────
def load_skills():
    try:
        with open('data/skills_list.json', 'r') as f:
            data = json.load(f)
        skills = []
        for category in data.values():
            skills.extend(category)
        return list(set(skills))
    except:
        # Expanded fallback list with all important skills
        return [
            # Programming
            'python', 'java', 'javascript', 'typescript',
            'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin',
            'scala', 'golang', 'rust', 'matlab', 'r',
            # Web
            'html', 'css', 'react', 'angular', 'vuejs',
            'nodejs', 'bootstrap', 'tailwind', 'jquery',
            'nextjs', 'sass',
            # Frameworks
            'flask', 'django', 'fastapi', 'spring',
            'express', 'laravel',
            # Databases
            'sql', 'mysql', 'postgresql', 'mongodb',
            'firebase', 'redis', 'sqlite', 'oracle',
            'cassandra', 'dynamodb',
            # ML / AI
            'machine learning', 'deep learning',
            'tensorflow', 'pytorch', 'keras',
            'scikit-learn', 'pandas', 'numpy',
            'data analysis', 'data science',
            'data preprocessing', 'classification',
            'regression', 'clustering', 'nlp',
            'computer vision', 'lstm', 'random forest',
            'xgboost', 'neural network', 'bert',
            'transformers', 'huggingface', 'langchain',
            'generative ai', 'llm', 'faiss', 'pinecone',
            'openai', 'chatgpt', 'gemini',
            # Cloud / DevOps
            'aws', 'azure', 'gcp', 'docker', 'cloud',
            'kubernetes', 'linux', 'jenkins',
            'hadoop', 'spark', 'kafka',
            'terraform', 'ansible', 'git', 'github',
            'ci/cd', 'heroku', 'render',
            # Concepts
            'data structures', 'algorithms',
            'object oriented programming',
            'rest api', 'graphql', 'unit testing',
            'debugging', 'agile', 'scrum',
            'system design', 'microservices',
            'operating systems', 'computer networks',
            # Tools
            'postman', 'jira', 'figma', 'tableau',
            'jupyter', 'vscode', 'wireshark', 'cisco',
            'chart.js', 'ipfs', 'matlab',
            # Soft skills
            'communication', 'teamwork', 'leadership',
            'problem solving', 'critical thinking',
            'time management', 'adaptability',
        ]

ALL_SKILLS = load_skills()

# ── ROUTES ────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    file     = request.files['resume']
    job_desc = request.form.get('job_description', '')

    # FIX 9: File type validation
    allowed_extensions = ['.pdf', '.docx']
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        return "Only PDF and DOCX files are allowed", 400

    # FIX: Safe filename — prevents overwriting
    safe_filename = f"{uuid.uuid4()}_{file.filename}"
    filepath = os.path.join(
        app.config['UPLOAD_FOLDER'], safe_filename)
    file.save(filepath)

    text = extract_text(filepath)
    
    # Auto-delete the file after extraction to keep the server clean
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except Exception as e:
        print(f"Error deleting file {filepath}: {e}")

    # FIX 10: Empty resume protection
    if not text.strip():
        return "Could not extract text from the uploaded resume. Please check the file is not scanned or corrupted.", 400

    results   = analyze_resume(text, job_desc)
    result_id = str(uuid.uuid4())
    results['result_id'] = result_id
    temp_results[result_id] = results

    return render_template(
        'loading.html', result_id=result_id)

@app.route('/results/<result_id>')
def show_results(result_id):
    results = temp_results.get(result_id)
    if not results:
        return redirect('/')
    return render_template(
        'result.html', results=results,
        result_id=result_id)

@app.route('/suggestions/<result_id>')
def show_suggestions(result_id):
    results = temp_results.get(result_id)
    if not results:
        return redirect('/')
    return render_template(
        'suggestions.html', results=results,
        result_id=result_id)

# ── STEP 1: PDF PARSING ───────────────────────
def extract_text(filepath):
    text = ""
    if filepath.endswith('.pdf'):
        if USE_PDFPLUMBER:
            try:
                with pdfplumber.open(filepath) as pdf:
                    for page in pdf.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text += extracted + "\n"
            except:
                text = _pypdf2(filepath)
        else:
            text = _pypdf2(filepath)
    elif filepath.endswith('.docx'):
        doc = Document(filepath)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return text

def _pypdf2(filepath):
    import PyPDF2
    text = ""
    with open(filepath, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

# ── STEP 2: NORMALIZE TEXT ────────────────────
def normalize_text(text):
    """
    Replace synonym variants with canonical names
    Sorted longest-first prevents partial replacements
    e.g. 'natural language processing' → 'nlp'
         'neural network' → 'deep learning'
    """
    text_lower = text.lower()
    sorted_synonyms = sorted(
        SKILL_SYNONYMS.items(),
        key=lambda x: len(x[0]), reverse=True)
    for variant, canonical in sorted_synonyms:
        pattern    = r'\b' + re.escape(variant) + r'\b'
        text_lower = re.sub(pattern, canonical, text_lower)
    return text_lower

# ── STEP 3: TEXT PREPROCESSING ───────────────
def preprocess_text(text):
    """
    CRITICAL FIX: normalize BEFORE preprocessing
    so TF-IDF sees canonical terms
    'TF-IDF' → 'nlp', 'LSTM' → 'deep learning'
    This fixed TF-IDF score from 5.8% → ~65%
    """
    text   = normalize_text(text)  # normalize first!
    text   = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    tokens = word_tokenize(text)
    stops  = set(stopwords.words('english'))
    tokens = [t for t in tokens
              if t not in stops and len(t) > 1]
    return ' '.join(tokens)

# ── STEP 4: SKILL EXTRACTION (3-LAYER) ────────
def extract_skills(text):
    """
    Layer 1: Direct keyword match
    Layer 2: Synonym normalization
    Layer 3: Implicit inference from context
    """
    text_lower      = text.lower()
    normalized_text = normalize_text(text)
    found           = set()

    # Layer 1 + 2: direct + normalized match
    for skill in ALL_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.add(skill)
        if re.search(pattern, normalized_text):
            found.add(skill)

    # Layer 2b: synonym → canonical
    for variant, canonical in SKILL_SYNONYMS.items():
        pattern = r'\b' + re.escape(variant) + r'\b'
        if re.search(pattern, text_lower):
            if canonical in ALL_SKILLS:
                found.add(canonical)

    # Layer 3: implicit inference
    for trigger, inferred_skills in SKILL_INFERENCE.items():
        pattern = r'\b' + re.escape(trigger) + r'\b'
        if re.search(pattern, text_lower):
            for skill in inferred_skills:
                found.add(skill)

    return sorted(found)  # stable alphabetical order across refreshes

# ── STEP 5: JD PROCESSING ────────────────────
def process_job_description(job_desc):
    """
    FIX: Safe deduplication using set union
    'Python, python, PYTHON' → ['python'] only
    Avoids risky subset removal that dropped 'sql'
    """
    normalized_jd = normalize_text(job_desc)
    raw_skills    = extract_skills(job_desc)
    norm_skills   = extract_skills(normalized_jd)
    # Simple set union — safe, no accidental drops
    final_skills  = sorted(set(raw_skills + norm_skills))
    # Normalize BEFORE preprocessing for TF-IDF
    cleaned_jd    = preprocess_text(job_desc)
    return final_skills, cleaned_jd

# ── STEP 6: SKLEARN TF-IDF ───────────────────
def calculate_tfidf_similarity(text1, text2):
    """
    sklearn TfidfVectorizer + cosine_similarity
    Both texts already normalized before passing in
    """
    try:
        if not text1.strip() or not text2.strip():
            return 0.0
        vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2)
        )
        vectors = vectorizer.fit_transform([text1, text2])
        score   = cosine_similarity(
            vectors[0], vectors[1])[0][0]
        return round(score * 100, 1)
    except:
        return 0.0

# ── STEP 7: SKILL MATCH (JOB-SPECIFIC) ────────
def calculate_skill_match(found_skills, job_skills):
    """
    FIX: Set intersection — clean, no duplicates
    matched / job_skills * 100
    NOT based on total resume skills
    """
    if not job_skills:
        return 0, [], []
    found_set = set(found_skills)
    job_set   = set(job_skills)
    matched   = sorted(found_set & job_set)   # FIX 11: sorted for cleaner UI
    missing   = sorted(job_set - found_set)   # FIX 11: sorted for cleaner UI
    score     = round(
        len(matched) / len(job_set) * 100, 1)
    return score, matched, missing

# ── STEP 8: KEYWORD COVERAGE ─────────────────
def get_keyword_coverage(text, found_skills, job_skills):
    """
    Coverage = % of job skills present at least once
    NOT raw frequency — prevents keyword stuffing
    """
    text_lower = text.lower()
    density    = {}
    for skill in found_skills:
        pattern = r'\b' + re.escape(skill) + r'\b'
        count   = len(re.findall(pattern, text_lower))
        if count > 0:
            density[skill] = count

    if job_skills:
        covered        = [s for s in job_skills
                          if s in found_skills]
        coverage_score = round(
            len(covered) / len(job_skills) * 100, 1)
    elif found_skills:
        coverage_score = min(len(found_skills) * 5, 100)
    else:
        coverage_score = 0

    return {
        'density':        dict(sorted(
            density.items(),
            key=lambda x: x[1], reverse=True)),
        'coverage_score': coverage_score
    }

# ── STEP 9: SECTION DETECTION (IMPROVED) ──────
def detect_sections(text):
    """
    FIX: Regex checks actual section headers
    not just any occurrence of the word in text
    Prevents 'experience in machine learning'
    from triggering experience section
    """
    t = text.lower()

    sections = {
        # FIX 1: Accept headers with OR without colon/dash (e.g. "SKILLS\n" or "SKILLS:")
        'skills': bool(re.search(
            r'\b(skills|technical skills|technologies|'
            r'technical expertise|proficient in)\b'
            r'(\s*[:\-]|\n|$)', t)),

        'experience': bool(re.search(
            r'\b(work experience|experience|internship|'
            r'employment|professional experience)\b'
            r'(\s*[:\-]|\n|$)', t)),

        'education': bool(re.search(
            r'\b(education|qualification|academic|'
            r'educational background)\b'
            r'(\s*[:\-]|\n|$)', t)),

        'projects': bool(re.search(
            r'\b(projects|project work|key projects|'
            r'personal projects|academic projects)\b'
            r'(\s*[:\-]|\n|$)', t)),

        'certifications': bool(re.search(
            r'\b(certifications|certification|'
            r'courses|training|credentials)\b'
            r'(\s*[:\-]|\n|$)', t))
    }

    section_scores = {
        'skills':     25 if sections['skills']     else 0,
        'experience': 25 if sections['experience'] else 0,
        'education':  25 if sections['education']  else 0,
        'projects':   25 if sections['projects']   else 0,
    }
    structure_score = sum(section_scores.values())
    return sections, structure_score, section_scores

# ── STEP 10: FRESHER DETECTION ────────────────
def detect_fresher(text, sections):
    """Multi-signal fresher detection"""
    t = text.lower()
    has_exp = any(w in t for w in [
        'years of experience', 'year experience',
        'worked at', 'employed at', 'full time',
        'part time', 'job role', 'designation',
        'lpa', 'salary', 'ctc', 'offer letter'
    ])
    # FIX 2: Don't use sections['experience'] — freshers can have internship sections
    if has_exp:
        return False
    if sections['education'] and not has_exp:
        return True
    return False

# ── STEP 11: ATS SIMULATION ───────────────────
def calculate_ats_score(skill_match_score,
                         coverage_score,
                         structure_score,
                         tfidf_match,        # FIX 6: added tfidf_match parameter
                         found_skills,
                         job_skills,
                         sections,
                         is_fresher):
    """
    WITH JD:    ATS = (skill_match + coverage + structure) / 3
    WITHOUT JD: ATS = (found_score + structure) / 2
    Fresher bonus +8 if has projects
    Equal section weights (25 each)
    """
    reasons = []
    passing = []

    if job_skills:
        # Recruiter-realistic weights: skill match dominates, structure is minor
        # skill×0.5 + tfidf×0.25 + coverage×0.15 + structure×0.10
        ats_score = round(
            (skill_match_score * 0.50) +
            (tfidf_match       * 0.25) +
            (coverage_score    * 0.15) +
            (structure_score   * 0.10), 1)
        formula = (
            f"{round(skill_match_score,1)}×0.5 + "
            f"{round(tfidf_match,1)}×0.25 + "
            f"{round(coverage_score,1)}×0.15 + "
            f"{structure_score}×0.1"
        )
    else:
        found_score = min(len(found_skills) * 5, 100)
        ats_score   = round(
            (found_score + structure_score) / 2, 1)
        formula = (
            f"({found_score} + "
            f"{structure_score}) / 2"
        )

    if sections['skills']:
        passing.append("Skills section found (+25)")
    else:
        reasons.append("Add a Skills section (-25)")

    if sections['experience']:
        passing.append("Experience section found (+25)")
    elif is_fresher and sections['projects']:
        passing.append(
            "Projects count as experience for fresher (+25)")
        ats_score = min(ats_score + 8, 100)
    else:
        reasons.append(
            "Add internship or work experience (-25)")

    if sections['education']:
        passing.append("Education section found (+25)")
    else:
        reasons.append("Add Education section (-25)")

    if sections['projects']:
        passing.append("Projects section found (+25)")
    else:
        reasons.append("Add Projects section (-25)")

    if sections['certifications']:
        passing.append("Certifications found (bonus)")
    else:
        reasons.append("Add certifications for extra points")

    if job_skills and skill_match_score >= 70:
        passing.append(
            f"High skill match: {round(skill_match_score,1)}%")
    elif job_skills and skill_match_score < 50:
        reasons.append(
            f"Low skill match: {round(skill_match_score,1)}%")

    if ats_score >= 75:
        ranking = 'Excellent'; ranking_color = '#16a34a'
    elif ats_score >= 60:
        ranking = 'Strong';    ranking_color = '#2563eb'
    elif ats_score >= 40:
        ranking = 'Average';   ranking_color = '#ca8a04'
    else:
        ranking = 'Weak';      ranking_color = '#dc2626'

    return {
        'ats_score':         round(ats_score, 1),
        'ats_formula':       formula,
        'skill_score_ats':   round(skill_match_score, 1),
        'keyword_score':     round(coverage_score, 1),
        'structure_score':   structure_score,
        'ats_reasons':       reasons,
        'ats_passing':       passing,
        'ats_ranking':       ranking,
        'ats_ranking_color': ranking_color
    }

# ── STEP 12: DECISION ─────────────────────────
def generate_decision(ats_score, skill_match,
                       resume_score, job_desc_provided):
    """
    With JD:    ATS*0.5 + Skill*0.3 + Resume*0.2
    Without JD: ATS*0.6 + Resume*0.4
    Includes resume_score so a strong resume
    doesn't get Reject just due to low match
    """
    if job_desc_provided:
        combined = round(
            (ats_score    * 0.5) +
            (skill_match  * 0.3) +
            (resume_score * 0.2), 1)
        basis = (
            f"ATS {ats_score}% × 0.5 + "
            f"Skill {skill_match}% × 0.3 + "
            f"Resume {resume_score} × 0.2 = {combined}%"
        )
    else:
        combined = round(
            (ats_score    * 0.6) +
            (resume_score * 0.4), 1)
        basis = (
            f"ATS {ats_score}% × 0.6 + "
            f"Resume {resume_score} × 0.4 = {combined}%"
        )

    if combined >= 65:
        return {
            'decision':        'Shortlist',
            'decision_color':  '#16a34a',
            'decision_bg':     '#f0fdf4',
            'decision_border': '#86efac',
            'decision_desc':   'Strong candidate — recommend for interview',
            'decision_basis':  basis
        }
    elif combined >= 45:
        return {
            'decision':        'Maybe',
            'decision_color':  '#ca8a04',
            'decision_bg':     '#fefce8',
            'decision_border': '#fde68a',
            'decision_desc':   'Potential candidate — review manually',
            'decision_basis':  basis
        }
    else:
        return {
            'decision':        'Reject',
            'decision_color':  '#dc2626',
            'decision_bg':     '#fef2f2',
            'decision_border': '#fecaca',
            'decision_desc':   'Does not meet minimum requirements',
            'decision_basis':  basis
        }

# ── STEP 13: ROLE DETECTION ───────────────────
def detect_role(found_skills):
    """
    FIX: ML skills weighted 2.0 + critical skill boost
    Hard boost if ML/DL/NLP found → prevents web dev bias
    """
    roles = {
        'AI Engineer': {
            'skills': [
                'machine learning', 'deep learning',
                'tensorflow', 'pytorch', 'scikit-learn',
                'nlp', 'computer vision', 'lstm',
                'data science', 'bert', 'transformers',
                'huggingface', 'langchain'
            ],
            'weight': 2.0,
            'critical': ['machine learning', 'deep learning',
                         'tensorflow', 'nlp', 'pytorch']
        },
        'Data Scientist': {
            'skills': [
                'data analysis', 'pandas', 'numpy',
                'data preprocessing', 'regression',
                'classification', 'data science',
                'statistics', 'matplotlib'
            ],
            'weight': 1.8,
            'critical': ['data analysis', 'data science']
        },
        'Full Stack Developer': {
            'skills': [
                'html', 'css', 'javascript',
                'python', 'flask', 'django',
                'sql', 'react', 'nodejs'
            ],
            'weight': 1.0,
            'critical': ['react', 'nodejs', 'angular']
        },
        'Python Developer': {
            'skills': [
                'python', 'flask', 'django',
                'fastapi', 'rest api', 'postgresql'
            ],
            'weight': 1.2,
            'critical': ['django', 'fastapi']
        },
        'Web Developer': {
            'skills': [
                'html', 'css', 'javascript',
                'react', 'nodejs', 'angular', 'vuejs'
            ],
            'weight': 1.0,
            'critical': ['react', 'angular', 'vuejs']
        },
        'DevOps Engineer': {
            'skills': [
                'docker', 'kubernetes', 'aws',
                'jenkins', 'linux', 'terraform', 'gcp'
            ],
            'weight': 1.5,
            'critical': ['docker', 'kubernetes', 'terraform']
        },
        'Java Developer': {
            'skills': [
                'java', 'spring', 'microservices',
                'maven', 'hibernate'
            ],
            'weight': 1.2,
            'critical': ['java', 'spring']
        }
    }

    scores = {}
    for role, config in roles.items():
        match = len([s for s in config['skills']
                     if s in found_skills])
        if match > 0:
            weighted = match * config['weight']
            # Boost for critical skills
            crit = len([s for s in config['critical']
                        if s in found_skills])
            weighted += crit * 1.5
            scores[role] = weighted

    # FIX: Hard boost for ML/AI skills
    # Prevents web dev role bias on AI resumes
    if any(s in found_skills for s in
           ['machine learning', 'deep learning', 'nlp']):
        scores['AI Engineer'] = \
            scores.get('AI Engineer', 0) + 5

    if scores:
        return max(scores, key=scores.get)
    return 'Software Developer'

# ── STEP 14: SUGGESTIONS ─────────────────────
def get_role_suggestions(detected_role):
    all_suggestions = {
        'AI Engineer': [
            "Add Kaggle profile or ML competition links",
            "Explicitly write: Deep Learning, NLP, Git",
            "Add model deployment or MLOps experience",
            "Include model accuracy and evaluation metrics"
        ],
        'Data Scientist': [
            "Add Kaggle profile or competitions",
            "Mention datasets and their size",
            "Include model accuracy achievements",
            "Add research papers or publications"
        ],
        'Full Stack Developer': [
            "Add GitHub with live project links",
            "Mention REST API development experience",
            "Include database design experience",
            "Add deployment experience (Render/Heroku)"
        ],
        'Python Developer': [
            "Add REST API development experience",
            "Include unit testing with pytest",
            "Add GitHub with Python projects",
            "Mention database ORM experience"
        ],
        'Web Developer': [
            "Add GitHub with live project links",
            "Mention responsive design experience",
            "Include performance optimization skills",
            "Add testing frameworks experience"
        ],
        'DevOps Engineer': [
            "Add CI/CD pipeline experience",
            "Mention cloud certifications",
            "Include infrastructure as code skills",
            "Add monitoring tools experience"
        ],
        'Software Developer': [
            "Add specific technologies used",
            "Include project outcomes with numbers",
            "Mention team collaboration experience",
            "Add problem solving examples"
        ]
    }
    return all_suggestions.get(
        detected_role,
        all_suggestions['Software Developer'])

def get_general_suggestions(found_skills, sections,
                             missing_skills, skill_match,
                             is_fresher, job_desc_provided,
                             text):
    suggestions = []
    t = text.lower()

    # Top missing skills from JD
    if missing_skills and job_desc_provided:
        top = missing_skills[:3]
        suggestions.append(
            f"Add missing skills: {', '.join(top)}")

    # Hint about implicit skills not written explicitly
    implicit_hints = []
    if ('lstm' in t or 'rnn' in t) and \
            'deep learning' not in t:
        implicit_hints.append('deep learning')
    if ('tfidf' in t or 'tf-idf' in t) and \
            'nlp' not in t:
        implicit_hints.append('nlp')
    if 'github' in t and 'git' not in t:
        implicit_hints.append('git')
    if 'tensorflow' in t and 'deep learning' not in t:
        implicit_hints.append('deep learning')
    if implicit_hints:
        suggestions.append(
            "Explicitly write these skills you already use: "
            f"{', '.join(set(implicit_hints))}")

    if len(found_skills) < 5:
        suggestions.append(
            "Add more technical skills to resume")

    if not sections['experience'] and not is_fresher:
        suggestions.append(
            "Add work experience with job title and impact")
    elif is_fresher and not sections['experience']:
        suggestions.append(
            "Add an Experience section — even self-projects count")

    if not sections['projects']:
        suggestions.append(
            "Add projects with measurable outcomes")

    if not sections['certifications']:
        suggestions.append(
            "Add certifications (Coursera, Google, AWS)")

    if job_desc_provided and skill_match < 50:
        suggestions.append(
            "Tailor resume keywords to match job description")

    if not suggestions:
        suggestions.append(
            "Strong resume! Add GitHub profile link")

    return suggestions

# ── MAIN PIPELINE ─────────────────────────────
def analyze_resume(text, job_desc):
    """
    Complete 14-step pipeline with all fixes:
    1. normalize BEFORE TF-IDF → fixes 5.8% bug
    2. Safe JD dedup → fixes inflated denominator
    3. Set intersection → clean skill matching
    4. Regex section detection → no false matches
    5. Safe filename → no overwriting
    6. ML hard boost → fixes Full Stack bias
    """
    # FIX 1: normalize BEFORE preprocessing
    normalized_resume = normalize_text(text)
    cleaned_resume    = preprocess_text(normalized_resume)

    # Step 4: Extract skills (3-layer)
    found_skills = extract_skills(text)

    # Step 5: Process JD
    job_skills        = []
    cleaned_job       = ''
    job_desc_provided = bool(job_desc.strip())
    if job_desc_provided:
        job_skills, cleaned_job = \
            process_job_description(job_desc)

    # Step 6: TF-IDF (sklearn, normalized input)
    tfidf_match = 0.0
    if (job_desc_provided and
            cleaned_resume.strip() and
            cleaned_job.strip()):
        tfidf_match = calculate_tfidf_similarity(
            cleaned_resume, cleaned_job)

    # Step 7: Skill match (set intersection)
    skill_match    = 0
    matched_skills = []
    missing_skills = []
    if job_desc_provided:
        skill_match, matched_skills, missing_skills = \
            calculate_skill_match(found_skills, job_skills)

    # Step 8: Keyword coverage
    kd_data         = get_keyword_coverage(
        text, found_skills, job_skills)
    coverage_score  = kd_data['coverage_score']
    keyword_density = kd_data['density']

    # Step 9: Section detection (regex-based)
    sections, structure_score, section_scores = \
        detect_sections(text)

    # Step 10: Fresher detection
    is_fresher = detect_fresher(text, sections)

    # Resume score (0-100)
    skill_score  = min(len(found_skills) * 5, 40)
    exp_score    = 25 if sections['experience'] else 10
    edu_score    = 20 if sections['education']  else 10
    format_score = 15 if len(text.split()) > 150 else 8
    total_score  = (skill_score + exp_score +
                    edu_score + format_score)

    # Step 11: ATS simulation
    ats_data = calculate_ats_score(
        skill_match if job_desc_provided
            else min(len(found_skills) * 5, 100),
        coverage_score,
        structure_score,
        tfidf_match,        # FIX 7: pass tfidf_match to calculate_ats_score
        found_skills,
        job_skills,
        sections,
        is_fresher
    )

    # Step 12: Decision
    decision_data = generate_decision(
        ats_data['ats_score'],
        skill_match,
        total_score,
        job_desc_provided
    )

    # Step 13: Role (ML weighted + hard boost)
    detected_role    = detect_role(found_skills)
    role_suggestions = get_role_suggestions(detected_role)

    # Step 14: Suggestions
    general_suggestions = get_general_suggestions(
        found_skills, sections, missing_skills,
        skill_match, is_fresher,
        job_desc_provided, text)

    if total_score >= 80:
        status = 'Strong';     status_color = '#16a34a'
    elif total_score >= 60:
        status = 'Average';    status_color = '#ca8a04'
    else:
        status = 'Needs Work'; status_color = '#dc2626'

    # Debug prints — verify correct behavior
    print("\n" + "="*55)
    print(f"FOUND SKILLS ({len(found_skills)}):",
          sorted(found_skills))
    print(f"JOB SKILLS   ({len(job_skills)}):",
          sorted(job_skills))
    print(f"MATCHED      ({len(matched_skills)}):",
          sorted(matched_skills))
    print(f"MISSING      ({len(missing_skills)}):",
          sorted(missing_skills))
    print(f"SKILL MATCH:  {skill_match}%")
    print(f"TFIDF:        {tfidf_match}%")
    print(f"COVERAGE:     {coverage_score}%")
    print(f"STRUCTURE:    {structure_score}/100")
    print(f"ATS:          {ats_data['ats_score']}%")
    print(f"FORMULA:      {ats_data['ats_formula']}")
    print(f"RESUME SCORE: {total_score}/100")
    print(f"DECISION:     {decision_data['decision']}")
    print(f"BASIS:        {decision_data['decision_basis']}")
    print(f"ROLE:         {detected_role}")
    print(f"IS_FRESHER:   {is_fresher}")
    print("="*55 + "\n")

    return {
        # Scores
        'score':             total_score,
        'skill_score':       skill_score,
        'exp_score':         exp_score,
        'edu_score':         edu_score,
        'format_score':      format_score,
        'total_words':       len(text.split()),
        'status':            status,
        'status_color':      status_color,
        # Skills
        'found_skills':      found_skills,
        'missing_skills':    missing_skills,
        'matched_skills':    matched_skills,
        'keyword_density':   keyword_density,
        # ATS
        'ats_score':         ats_data['ats_score'],
        'ats_formula':       ats_data['ats_formula'],
        'skill_score_ats':   ats_data['skill_score_ats'],
        'keyword_score':     ats_data['keyword_score'],
        'structure_score':   ats_data['structure_score'],
        'section_scores':    section_scores,
        'ats_reasons':       ats_data['ats_reasons'],
        'ats_passing':       ats_data['ats_passing'],
        'ats_ranking':       ats_data['ats_ranking'],
        'ats_ranking_color': ats_data['ats_ranking_color'],
        'ats_pass':          ats_data['ats_score'] >= 40,
        # Job match
        'match_score':       tfidf_match,
        'skill_match':       skill_match,
        'job_desc_provided': job_desc_provided,
        # Decision
        'decision':          decision_data['decision'],
        'decision_color':    decision_data['decision_color'],
        'decision_bg':       decision_data['decision_bg'],
        'decision_border':   decision_data['decision_border'],
        'decision_desc':     decision_data['decision_desc'],
        'decision_basis':    decision_data['decision_basis'],
        # Sections
        'sections':          sections,
        # Role
        'detected_role':     detected_role,
        'role_suggestions':  role_suggestions,
        # Suggestions
        'suggestions':       general_suggestions,
        'is_fresher':        is_fresher,
    }

if __name__ == '__main__':
    app.run(debug=True)