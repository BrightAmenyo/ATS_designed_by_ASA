# ASA ATS Resume Classifier & Optimizer

An AI-powered system developed by the American Statistical Association to help job seekers optimize their resumes for Applicant Tracking Systems (ATS).

## Features

- **Resume Classification**: AI-powered analysis of resume ATS compatibility
- **Keyword Analysis**: Extract and compare job-specific keywords
- **Smart Recommendations**: Get actionable suggestions to improve your resume
- **Interactive Chatbot**: Real-time guidance for resume optimization

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. Run the application:
```bash
streamlit run app.py
```

## Usage

1. Upload your resume (PDF, DOCX, or TXT format)
2. Paste the job description
3. View your ATS compatibility score and analysis
4. Get AI-powered suggestions for improvement
5. Use the chatbot for real-time optimization guidance

## Technical Details

- Natural Language Processing using SpaCy and NLTK
- Machine Learning with scikit-learn
- Deep Learning using BERT for semantic analysis
- Interactive UI with Streamlit

## Requirements

- Python 3.8+
- See requirements.txt for full dependencies

## License

Copyright © 2025 American Statistical Association. All rights reserved.
