import nlp_engine

# 📄 YOUR ACTUAL RESUME TEXT
resume_text = """M Mukhesh Balaji
Andhra Pradesh | balajimatcha1001@gmail.com | 8309669487 | https://github.com/mukheshbalaji1001
PROFILE
Aspiring AI Engineer and Full-Stack Developer with strong expertise in Machine Learning, Python, and MySQL...
EDUCATION
Bachelor of Technology in Computer Science (Artificial Intelligence)
November 2022 – Present
Amrita Vishwa Vidyapeetham, Kerala
GPA: 6.5/10.0
PROJECTS
NLP Based Resume Analyzer
March 2025
South India Tourism Platform
March 2025
TECHNICAL SKILLS
Languages: Python, C, SQL, JavaScript
Web Technologies: HTML, CSS, Flask
Database: MySQL
Libraries/Tools: OpenCV, Scikit-learn, Pandas, NumPy, Git, GitHub
"""

# 📝 THE TCS JOB DESCRIPTION
jd_text = """Graduate Software Engineer
Tata Consultancy Services (TCS)
Assistant System Engineer Trainee
B.Tech / B.E / MCA / M.Sc graduates
Required Skills: Java / Python / C++, DBMS, SQL, OOPs, and Data Structures, HTML, CSS, JavaScript, Git and VS Code
"""

print("\n🚀 --- TESTING FINAL ATS LOGIC --- 🚀\n")

results = nlp_engine.get_ats_score(resume_text, jd_text)

print(f"✅ ATS SCORE:   {results['ats_score']}%")
print(f"✅ IS FRESHER:  {results['is_fresher']}")
print(f"✅ EXP BAR:     {results['exp_score']}/25")
print(f"✅ EDU MATCH:   {results['edu_score']}/20")
print(f"✅ STRUCTURE:   {results['structure_score']}/100")
print(f"✅ DECISION:    {results['decision']}")

if results['is_fresher'] and results['exp_score'] == 25:
    print("\n🎉 SUCCESS: The Experience Pivot is working! Projects now count as Experience.")
else:
    print("\n❌ FAILED: Still not recognizing the student status properly.")
