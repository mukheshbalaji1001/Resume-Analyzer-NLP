import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'ats-analyzer-secret-dev'
    UPLOAD_FOLDER = 'uploads'
    ALLOWED_EXTENSIONS = {'.pdf', '.docx'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB limit
    
    # NLP Weights
    SKILL_MATCH_WEIGHT = 0.50
    TFIDF_MATCH_WEIGHT = 0.25
    KEYWORD_COVERAGE_WEIGHT = 0.15
    STRUCTURE_WEIGHT = 0.10
    
    # Fraud Detection
    KEYWORD_STUFFING_THRESHOLD = 15  # Max occurrences of a single keyword
