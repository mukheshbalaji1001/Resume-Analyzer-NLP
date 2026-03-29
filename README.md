# 📊 AI Resume Analyzer with ATS Simulation

Hey! 👋 Welcome to my AI Resume Analyzer project. 

I built this project to simulate how real-world Applicant Tracking Systems (ATS) read and score our resumes. Instead of just doing a basic keyword search, this tool uses natural language processing (NLP) to actually understand what a candidate wrote and compare it to a Job Description (JD).

It gives you a clear "Shortlist", "Maybe", or "Reject" decision based on a realistic grading formula!

---

## 📸 Screenshots

*   **Home Dashboard:** 
<img src="screenshots/home.png" alt="Home Page" width="800"/>

*   **Upload Dashboard:** 
<img src="screenshots/analyze.png" alt="Upload Page" width="800"/>

*   **Results & Skill Gap View:** 
<img src="screenshots/result.png" alt="Results Decision" width="800"/>

*   **Actionable Insights:** 
<img src="screenshots/suggestion.png" alt="Suggestions Page" width="800"/>

---

## ✨ What makes this tool smart?

Most basic resume scanners just check if you typed the exact word from the JD. My tool does a few extra things:

1. **It understands synonyms:** If the job asks for "LLM" and your resume says "ChatGPT", my algorithm knows they mean the same thing and gives you credit.
2. **It infers unspoken skills:** If your resume mentions "TensorFlow", the system is smart enough to infer that you know "Deep Learning".
3. **It uses TF-IDF Semantic Matching:** Instead of just counting words, it uses *Scikit-Learn* to mathematically compare the language of your resume against the JD to see how closely your experience matches the job context.
4. **It detects your job role:** It analyzes your skillset to confidently classify if you are an AI Engineer, Full Stack Developer, Data Scientist, etc.

---

## 🧮 How does it score you?

To make it act like a real, ruthless corporate ATS, the final score isn't just an average. It uses a specific weighted formula:

*   **50% - Skill Match:** (The most important thing. Do you have the required technical skills?)
*   **25% - TF-IDF Match:** (Does your resume's vocabulary and context actually match the job description?)
*   **15% - Keyword Coverage:** (How much of the JD did you cover?)
*   **10% - Resume Structure:** (Did you format it correctly with Education, Skills, and Projects sections?)

*(Note: Freshers with strong project sections get a small bonus to make up for lacking a formal 'Experience' section!)*

---

## 🛠 Tech Stack

*   **Backend:** Python, Flask
*   **Machine Learning / NLP:** Scikit-Learn (TF-IDF), NLTK (Stopword removal)
*   **File Parsing:** PDFPlumber, python-docx
*   **Frontend:** HTML5, Vanilla CSS, JS

---

## 🚀 How to Run it on Your Machine

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MukheshBalaji/Resume-Analyzer.git
   cd Resume-Analyzer
   ```

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Flask server:**
   ```bash
   python app.py
   ```

5. **Open it in your browser:**
   Go to `http://127.0.0.1:5000` to start uploading resumes!
