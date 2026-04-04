from flask import Flask, render_template, request, redirect, url_for
import os
import uuid
import nlp_engine as nlp
from config import Config
from utils.logger import logger

app = Flask(__name__)
app.config.from_object(Config)

# 🧠 IN-MEMORY STORAGE (Stateless, no DB)
temp_results = {}

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'resume' not in request.files:
        logger.error("No resume file provided")
        return redirect(url_for('upload_page'))
    
    file = request.files['resume']
    job_desc = request.form.get('job_description', '')
    
    if file.filename == '':
        logger.warn("Empty filename")
        return redirect(url_for('upload_page'))
    
    # 🚀 START ANALYSIS
    logger.analysis_start(file.filename)
    
    result_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in app.config['ALLOWED_EXTENSIONS']:
        return "Unsupported file type", 400
        
    safe_filename = f"{result_id}{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
    
    try:
        file.save(filepath)
        
        # ── NLP ANALYSIS ──
        logger.info("Extracting text and running NLP engine...")
        text = nlp.extract_text(filepath)
        if not text.strip():
            logger.error("Failed to extract text")
            return "Could not read file content", 400
            
        analysis = nlp.get_ats_score(text, job_desc)
        analysis['result_id'] = result_id
        analysis['filename'] = file.filename
        
        # ── TEMPORARY STORAGE ──
        temp_results[result_id] = analysis
        
        # Keep memory clean (limit to last 20 results)
        if len(temp_results) > 20:
            first_key = next(iter(temp_results))
            del temp_results[first_key]
            
        logger.success(f"Analysis Complete for {result_id}")
        
    finally:
        # Cleanup file after analysis
        if os.path.exists(filepath):
            os.remove(filepath)
            
    return render_template('loading.html', result_id=result_id)

@app.route('/results/<result_id>')
def results_page(result_id):
    results = temp_results.get(result_id)
    if not results:
        return redirect(url_for('index'))
    return render_template('result.html', results=results, result_id=result_id)

@app.route('/suggestions/<result_id>')
def suggestions_page(result_id):
    results = temp_results.get(result_id)
    if not results:
        return redirect(url_for('index'))
    return render_template('suggestions.html', results=results, result_id=result_id)

if __name__ == '__main__':
    app.run(debug=True)