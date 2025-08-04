from sklearn.feature_extraction.text import TfidfVectorizer
import spacy
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import re
import streamlit as st

class JobAnalyzer:
    def __init__(self):
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            st.warning("SpaCy model not found. Some features may be limited.")
            self.nlp = None
            
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
            
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
    
    def extract_keywords(self, job_description):
        """Extract important keywords from job description using TF-IDF"""
        if not job_description:
            return []
            
        try:
            # Preprocess job description
            processed_text = self._preprocess_text(job_description)
            
            if not processed_text:
                return []
            
            # Vectorize the text
            tfidf_matrix = self.vectorizer.fit_transform([processed_text])
            
            # Get feature names (words)
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Get TF-IDF scores
            tfidf_scores = tfidf_matrix.toarray()[0]
            
            # Create word-score pairs and sort by score
            word_scores = list(zip(feature_names, tfidf_scores))
            word_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Extract top keywords (words with highest TF-IDF scores)
            keywords = [word for word, score in word_scores[:15] if score > 0]
            
            # Add technical skills and common job requirements
            keywords.extend(self._extract_technical_skills(job_description))
            keywords.extend(self._extract_requirements(job_description))
            
            # Remove duplicates and filter out very short words
            keywords = list(set([kw for kw in keywords if len(kw) > 2]))
            
            return keywords[:25]  # Limit to top 25 keywords
            
        except Exception as e:
            st.warning(f"Keyword extraction error: {str(e)}")
            return []
    
    def get_matching_keywords(self, resume_text, keywords):
        """Find keywords that are present in the resume"""
        if not resume_text or not keywords:
            return []
            
        try:
            resume_lower = resume_text.lower()
            matching = []
            
            for keyword in keywords:
                if keyword and len(keyword) > 1:
                    # Check for exact match and partial matches
                    if keyword.lower() in resume_lower:
                        matching.append(keyword)
                    # Also check for word boundaries to avoid false positives
                    elif re.search(r'\b' + re.escape(keyword.lower()) + r'\b', resume_lower):
                        matching.append(keyword)
            
            return list(set(matching))
            
        except Exception as e:
            st.warning(f"Matching keywords error: {str(e)}")
            return []
    
    def get_missing_keywords(self, resume_text, keywords):
        """Find keywords that are missing from the resume"""
        if not resume_text or not keywords:
            return keywords if keywords else []
            
        try:
            matching_keywords = self.get_matching_keywords(resume_text, keywords)
            missing = [kw for kw in keywords if kw not in matching_keywords]
            return missing
            
        except Exception as e:
            st.warning(f"Missing keywords error: {str(e)}")
            return keywords
    
    def _preprocess_text(self, text):
        """Preprocess text by removing special characters and normalizing"""
        if not text:
            return ""
            
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Remove excessive special characters but keep some structure
            text = re.sub(r'[^\w\s\-\.]', ' ', text)
            text = re.sub(r'\s+', ' ', text)
            
            # Tokenize
            try:
                tokens = word_tokenize(text)
            except:
                tokens = text.split()
            
            # Remove stopwords and very short words
            tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
            
            # Lemmatize using spaCy if available
            if self.nlp is not None:
                try:
                    doc = self.nlp(' '.join(tokens))
                    lemmatized = [token.lemma_ for token in doc if not token.is_space]
                    return ' '.join(lemmatized)
                except:
                    pass
            
            # Fallback without lemmatization
            return ' '.join(tokens)
            
        except Exception as e:
            st.warning(f"Text preprocessing error: {str(e)}")
            return text.lower() if text else ""
    
    def _extract_technical_skills(self, text):
        """Extract technical skills from text using spaCy NER and pattern matching"""
        skills = []
        
        if not text:
            return skills
            
        try:
            # Extract named entities if spaCy is available
            if self.nlp is not None:
                try:
                    doc = self.nlp(text)
                    for ent in doc.ents:
                        if ent.label_ in ['ORG', 'PRODUCT'] and len(ent.text) > 2:
                            skills.append(ent.text.strip())
                except:
                    pass
            
            # Enhanced pattern matching for technical skills
            skill_patterns = {
                'programming': r'\b(python|java|c\+\+|javascript|typescript|sql|r|matlab|scala|go|rust|swift|kotlin)\b',
                'web': r'\b(html|css|react|angular|vue|node\.?js|express|django|flask|spring)\b',
                'data': r'\b(machine learning|deep learning|artificial intelligence|nlp|neural networks|data science|analytics)\b',
                'cloud': r'\b(aws|azure|gcp|google cloud|docker|kubernetes|terraform)\b',
                'tools': r'\b(git|jenkins|jira|confluence|tableau|power bi|excel)\b',
                'databases': r'\b(mysql|postgresql|mongodb|redis|elasticsearch|oracle)\b',
                'frameworks': r'\b(tensorflow|pytorch|scikit-learn|pandas|numpy|spark|hadoop)\b'
            }
            
            for category, pattern in skill_patterns.items():
                matches = re.findall(pattern, text.lower(), re.IGNORECASE)
                skills.extend(matches)
            
            # Clean and deduplicate
            skills = [skill.strip() for skill in skills if skill and len(skill.strip()) > 1]
            return list(set(skills))
            
        except Exception as e:
            st.warning(f"Technical skills extraction error: {str(e)}")
            return []
    
    def _extract_requirements(self, text):
        """Extract job requirements using pattern matching"""
        requirements = []
        
        if not text:
            return requirements
            
        try:
            # Enhanced requirement patterns
            requirement_patterns = [
                r'\b\d+\+?\s*years?\s*(of\s*)?experience\b',
                r'\b(bachelor|master|phd|degree)\b',
                r'\b(certification|certified|license)\b',
                r'\b(required|must have|essential|mandatory)\b',
                r'\b(preferred|nice to have|plus|bonus)\b'
            ]
            
            # Find sentences containing requirement patterns
            sentences = re.split(r'[.!?\n]+', text)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 10:  # Skip very short sentences
                    for pattern in requirement_patterns:
                        if re.search(pattern, sentence.lower()):
                            # Extract key phrases from the requirement sentence
                            if self.nlp is not None:
                                try:
                                    doc = self.nlp(sentence)
                                    for chunk in doc.noun_chunks:
                                        chunk_text = chunk.text.strip()
                                        if len(chunk_text) > 3 and len(chunk_text) < 50:
                                            requirements.append(chunk_text)
                                except:
                                    # Fallback: extract meaningful phrases
                                    words = sentence.split()
                                    if len(words) > 2:
                                        requirements.append(' '.join(words[:5]))
                            else:
                                # Simple extraction without spaCy
                                words = sentence.split()
                                if len(words) > 2:
                                    requirements.append(' '.join(words[:5]))
            
            # Clean and deduplicate
            requirements = [req.strip() for req in requirements if req and len(req.strip()) > 3]
            return list(set(requirements))[:10]  # Limit to top 10
            
        except Exception as e:
            st.warning(f"Requirements extraction error: {str(e)}")
            return []
