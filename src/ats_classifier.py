from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
import streamlit as st

class ATSClassifier:
    def __init__(self):
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        # Use lightweight TF-IDF for semantic similarity instead of BERT
    
    def get_ats_score(self, resume_text, job_description):
        """Calculate ATS compatibility score based on multiple factors"""
        if not resume_text or not job_description:
            return 0.0
            
        try:
            scores = []
            
            # 1. Keyword matching score (40%)
            keyword_score = self._calculate_keyword_match(resume_text, job_description)
            scores.append(keyword_score * 0.4)
            
            # 2. Semantic similarity score (30%)
            semantic_score = self._calculate_semantic_similarity(resume_text, job_description)
            scores.append(semantic_score * 0.3)
            
            # 3. Format and structure score (15%)
            format_score = self._evaluate_format(resume_text)
            scores.append(format_score * 0.15)
            
            # 4. Length and completeness score (15%)
            length_score = self._evaluate_length_and_completeness(resume_text)
            scores.append(length_score * 0.15)
            
            # Calculate final score (0-100)
            final_score = sum(scores) * 100
            return min(100, max(0, final_score))  # Ensure score is between 0 and 100
            
        except Exception as e:
            st.error(f"Error calculating ATS score: {str(e)}")
            return 0.0
    
    def get_detailed_match_breakdown(self, resume_text, job_description, resume_sections):
        """Get detailed breakdown of match percentages by category"""
        breakdown = {
            'overall_score': 0.0,
            'skills_match': 0.0,
            'experience_match': 0.0,
            'education_match': 0.0,
            'format_match': 0.0,
            'keyword_match': 0.0
        }
        
        if not resume_text or not job_description:
            return breakdown
            
        try:
            # Skills Match (based on technical skills and competencies)
            skills_text = ' '.join(resume_sections.get('skills', []))
            if skills_text:
                breakdown['skills_match'] = self._calculate_skills_match(skills_text, job_description) * 100
            else:
                breakdown['skills_match'] = self._calculate_skills_match(resume_text, job_description) * 100
            
            # Experience Match (based on work history relevance)
            experience_text = ' '.join(resume_sections.get('experience', []))
            if experience_text:
                breakdown['experience_match'] = self._calculate_experience_match(experience_text, job_description) * 100
            else:
                breakdown['experience_match'] = self._calculate_experience_match(resume_text, job_description) * 100
            
            # Education Match (based on degree requirements)
            education_text = ' '.join(resume_sections.get('education', []))
            if education_text:
                breakdown['education_match'] = self._calculate_education_match(education_text, job_description) * 100
            else:
                breakdown['education_match'] = self._calculate_education_match(resume_text, job_description) * 100
            
            # Format Match (resume structure and presentation)
            breakdown['format_match'] = self._evaluate_format(resume_text) * 100
            
            # Keyword Match (overall keyword alignment)
            breakdown['keyword_match'] = self._calculate_keyword_match(resume_text, job_description) * 100
            
            # Calculate weighted overall score
            breakdown['overall_score'] = (
                breakdown['skills_match'] * 0.25 +
                breakdown['experience_match'] * 0.25 +
                breakdown['education_match'] * 0.15 +
                breakdown['format_match'] * 0.15 +
                breakdown['keyword_match'] * 0.20
            )
            
            # Ensure all scores are between 0 and 100
            for key in breakdown:
                breakdown[key] = min(100, max(0, breakdown[key]))
                
        except Exception as e:
            st.warning(f"Error calculating detailed breakdown: {str(e)}")
        
        return breakdown
    
    def _calculate_keyword_match(self, resume_text, job_description):
        """Calculate keyword matching score using TF-IDF"""
        try:
            # Vectorize texts
            tfidf_matrix = self.tfidf.fit_transform([resume_text, job_description])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return float(similarity)
        except Exception as e:
            st.warning(f"Keyword matching error: {str(e)}")
            return 0.0
    
    def _calculate_semantic_similarity(self, resume_text, job_description):
        """Calculate semantic similarity using advanced TF-IDF with n-grams"""
        try:
            # Use TF-IDF with bigrams for better semantic understanding
            vectorizer = TfidfVectorizer(
                stop_words='english',
                ngram_range=(1, 2),
                max_features=500
            )
            
            # Vectorize texts
            tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return float(similarity)
        except Exception as e:
            st.warning(f"Semantic similarity error: {str(e)}")
            return 0.0
    
    def _evaluate_format(self, resume_text):
        """Evaluate resume format and structure"""
        try:
            score = 1.0
            
            if not resume_text:
                return 0.0
            
            # Check for section headers (more flexible)
            section_keywords = {
                'experience': ['experience', 'employment', 'work', 'professional', 'career'],
                'education': ['education', 'academic', 'degree', 'university', 'college'],
                'skills': ['skills', 'competencies', 'technical', 'abilities', 'proficient']
            }
            
            for section, keywords in section_keywords.items():
                if not any(keyword in resume_text.lower() for keyword in keywords):
                    score -= 0.15
            
            # Check for contact information
            contact_patterns = [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # email
                r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b',  # phone
                r'linkedin\.com/\S+'  # LinkedIn
            ]
            
            contact_found = 0
            for pattern in contact_patterns:
                if re.search(pattern, resume_text):
                    contact_found += 1
            
            if contact_found == 0:
                score -= 0.3
            elif contact_found == 1:
                score -= 0.1
            
            # Check for proper structure indicators
            structure_indicators = [
                r'\n\s*\n',  # paragraph breaks
                r'[•\-\*]',  # bullet points
                r'\b(19|20)\d{2}\b'  # dates
            ]
            
            for pattern in structure_indicators:
                if re.search(pattern, resume_text):
                    score += 0.05
            
            return max(0, min(1, score))
            
        except Exception as e:
            st.warning(f"Format evaluation error: {str(e)}")
            return 0.5
    
    def _evaluate_length_and_completeness(self, resume_text):
        """Evaluate resume length and completeness"""
        try:
            score = 1.0
            
            if not resume_text:
                return 0.0
            
            # Check word count (ideal range: 200-800 words)
            word_count = len(resume_text.split())
            if word_count < 200:
                score -= 0.4
            elif word_count < 300:
                score -= 0.2
            elif word_count > 1000:
                score -= 0.3
            elif word_count > 800:
                score -= 0.1
            
            # Check for bullet points or list formatting
            if re.search(r'[•\-\*]|\n\s*[-•]|\n\s*\d+\.', resume_text):
                score += 0.1
            else:
                score -= 0.2
            
            # Check for dates (work experience, education)
            date_patterns = [
                r'\b(19|20)\d{2}\b',  # years
                r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',  # months
                r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\b'
            ]
            
            date_found = any(re.search(pattern, resume_text, re.IGNORECASE) for pattern in date_patterns)
            if not date_found:
                score -= 0.2
            
            # Check for action verbs (indicates experience descriptions)
            action_verbs = [
                'managed', 'developed', 'created', 'implemented', 'designed', 'led', 'coordinated',
                'analyzed', 'improved', 'increased', 'achieved', 'delivered', 'executed'
            ]
            
            action_verb_found = any(verb in resume_text.lower() for verb in action_verbs)
            if action_verb_found:
                score += 0.1
            else:
                score -= 0.1
            
            return max(0, min(1, score))
            
        except Exception as e:
            st.warning(f"Length/completeness evaluation error: {str(e)}")
            return 0.5
    
    def train(self, resumes, job_descriptions, labels):
        """Train the classifier model"""
        # Create feature vectors
        X = self._create_feature_vectors(resumes, job_descriptions)
        
        # Train the model
        self.model.fit(X, labels)
    
    def _create_feature_vectors(self, resumes, job_descriptions):
        """Create feature vectors for training"""
        features = []
        
        for resume, job in zip(resumes, job_descriptions):
            feature_vector = []
            
            # Add keyword matching score
            feature_vector.append(self._calculate_keyword_match(resume, job))
            
            # Add semantic similarity score
            feature_vector.append(self._calculate_semantic_similarity(resume, job))
            
            # Add format score
            feature_vector.append(self._evaluate_format(resume))
            
            # Add length score
            feature_vector.append(self._evaluate_length_and_completeness(resume))
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def _calculate_skills_match(self, skills_text, job_description):
        """Calculate how well skills match job requirements"""
        try:
            # Extract technical skills from both texts
            skills_keywords = ['python', 'java', 'sql', 'excel', 'programming', 'software', 'technical', 'analytics', 'data', 'machine learning']
            
            skills_lower = skills_text.lower()
            job_lower = job_description.lower()
            
            # Count matching technical skills
            matching_skills = 0
            total_job_skills = 0
            
            for skill in skills_keywords:
                if skill in job_lower:
                    total_job_skills += 1
                    if skill in skills_lower:
                        matching_skills += 1
            
            # Use TF-IDF for semantic similarity as fallback
            if total_job_skills == 0:
                vectorizer = TfidfVectorizer(stop_words='english', max_features=50)
                try:
                    tfidf_matrix = vectorizer.fit_transform([skills_text, job_description])
                    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
                    return float(similarity)
                except:
                    return 0.0
            
            return matching_skills / total_job_skills if total_job_skills > 0 else 0.0
            
        except Exception as e:
            st.warning(f"Skills match calculation error: {str(e)}")
            return 0.0
    
    def _calculate_experience_match(self, experience_text, job_description):
        """Calculate how well experience matches job requirements"""
        try:
            # Look for experience indicators
            experience_indicators = ['years', 'experience', 'worked', 'managed', 'led', 'developed', 'implemented']
            job_lower = job_description.lower()
            exp_lower = experience_text.lower()
            
            # Check for required years of experience
            years_required = re.search(r'(\d+)\+?\s*years?', job_lower)
            years_in_resume = re.findall(r'(\d+)\+?\s*years?', exp_lower)
            
            years_match = 0.5  # Default moderate match
            if years_required and years_in_resume:
                required_years = int(years_required.group(1))
                resume_years = [int(year) for year in years_in_resume]
                max_resume_years = max(resume_years) if resume_years else 0
                
                if max_resume_years >= required_years:
                    years_match = 1.0
                elif max_resume_years >= required_years * 0.7:
                    years_match = 0.8
                else:
                    years_match = 0.3
            
            # Check for relevant industry keywords
            industry_match = 0.0
            industry_keywords = re.findall(r'\b(\w+)\s+(?:company|corp|inc|ltd)\b', job_lower)
            if industry_keywords:
                for keyword in industry_keywords:
                    if keyword in exp_lower:
                        industry_match += 0.2
                industry_match = min(1.0, industry_match)
            else:
                industry_match = 0.5  # Default if no specific industry mentioned
            
            # Combine years and industry match
            return (years_match * 0.6 + industry_match * 0.4)
            
        except Exception as e:
            st.warning(f"Experience match calculation error: {str(e)}")
            return 0.0
    
    def _calculate_education_match(self, education_text, job_description):
        """Calculate how well education matches job requirements"""
        try:
            edu_lower = education_text.lower()
            job_lower = job_description.lower()
            
            # Check for degree requirements
            degree_patterns = {
                'phd': ['phd', 'doctorate', 'doctoral'],
                'master': ['master', 'masters', 'm.s.', 'm.a.', 'mba'],
                'bachelor': ['bachelor', 'bachelors', 'b.s.', 'b.a.', 'undergraduate']
            }
            
            required_degree = None
            resume_degrees = []
            
            # Find required degree in job description
            for degree, patterns in degree_patterns.items():
                if any(pattern in job_lower for pattern in patterns):
                    required_degree = degree
                    break
            
            # Find degrees in resume
            for degree, patterns in degree_patterns.items():
                if any(pattern in edu_lower for pattern in patterns):
                    resume_degrees.append(degree)
            
            # Calculate degree match
            degree_match = 0.5  # Default moderate match
            if required_degree:
                if required_degree in resume_degrees:
                    degree_match = 1.0
                elif required_degree == 'bachelor' and ('master' in resume_degrees or 'phd' in resume_degrees):
                    degree_match = 1.0  # Higher degree satisfies lower requirement
                elif required_degree == 'master' and 'phd' in resume_degrees:
                    degree_match = 1.0
                else:
                    degree_match = 0.2
            elif resume_degrees:  # No specific requirement but has degree
                degree_match = 0.8
            
            # Check for relevant field of study
            field_keywords = ['computer science', 'engineering', 'business', 'mathematics', 'statistics', 'data science']
            field_match = 0.5  # Default
            
            for field in field_keywords:
                if field in job_lower and field in edu_lower:
                    field_match = 1.0
                    break
                elif field in job_lower:
                    field_match = 0.3  # Required but not found
            
            return (degree_match * 0.7 + field_match * 0.3)
            
        except Exception as e:
            st.warning(f"Education match calculation error: {str(e)}")
            return 0.0
