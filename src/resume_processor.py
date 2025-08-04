import docx
from pdfminer.high_level import extract_text
import nltk
import spacy
from bs4 import BeautifulSoup
import re
import io
import streamlit as st

class ResumeProcessor:
    def __init__(self):
        # Download required NLTK data quietly
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
        except Exception as e:
            st.warning(f"NLTK download issue: {e}")
        
        # Load spaCy model with error handling
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            st.error("SpaCy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
            self.nlp = None
            
        try:
            self.stop_words = set(nltk.corpus.stopwords.words('english'))
        except:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
    
    def extract_text(self, file):
        """Extract text from various file formats"""
        try:
            file_extension = file.name.split('.')[-1].lower()
            
            if file_extension == 'pdf':
                return self._extract_from_pdf(file)
            elif file_extension == 'docx':
                return self._extract_from_docx(file)
            elif file_extension == 'txt':
                # Handle both string and bytes
                content = file.read()
                if isinstance(content, bytes):
                    return content.decode('utf-8')
                return content
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
        except Exception as e:
            st.error(f"Error extracting text from file: {str(e)}")
            return ""
    
    def _extract_from_pdf(self, file):
        """Extract text from PDF files"""
        try:
            # Create a BytesIO object from the uploaded file
            file_bytes = io.BytesIO(file.read())
            text = extract_text(file_bytes)
            return text if text else ""
        except Exception as e:
            st.error(f"Error extracting PDF text: {str(e)}")
            return ""
    
    def _extract_from_docx(self, file):
        """Extract text from DOCX files"""
        try:
            # Create a BytesIO object from the uploaded file
            file_bytes = io.BytesIO(file.read())
            doc = docx.Document(file_bytes)
            text = '\n'.join([paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()])
            return text if text else ""
        except Exception as e:
            st.error(f"Error extracting DOCX text: {str(e)}")
            return ""
    
    def preprocess_text(self, text):
        """Preprocess the extracted text"""
        if not text:
            return ""
            
        try:
            # Remove HTML tags if any
            text = BeautifulSoup(text, "html.parser").get_text()
            
            # Clean up extra whitespace but preserve structure
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
            
            # Only do advanced preprocessing if spaCy is available
            if self.nlp is not None:
                # Tokenization and removal of stopwords (but keep important words)
                tokens = nltk.word_tokenize(text.lower())
                # Keep words that are longer than 2 characters or are not stopwords
                tokens = [token for token in tokens if len(token) > 2 or token not in self.stop_words]
                
                # Lemmatization using spaCy
                doc = self.nlp(' '.join(tokens))
                lemmatized_tokens = [token.lemma_ for token in doc if not token.is_space]
                
                return ' '.join(lemmatized_tokens)
            else:
                # Fallback preprocessing without spaCy
                text = text.lower()
                # Remove excessive punctuation but keep some structure
                text = re.sub(r'[^a-zA-Z0-9\s\-\.]', ' ', text)
                text = re.sub(r'\s+', ' ', text)
                return text.strip()
                
        except Exception as e:
            st.warning(f"Text preprocessing error: {str(e)}")
            return text.lower().strip()
    
    def extract_sections(self, text):
        """Extract different sections from the resume with improved detection"""
        sections = {
            'education': [],
            'experience': [],
            'skills': [],
            'projects': [],
            'contact': [],
            'summary': []
        }
        
        if not text:
            return sections
            
        try:
            # Clean and normalize text
            text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            # Enhanced section headers with more patterns
            section_patterns = {
                'education': [
                    r'\b(education|academic|qualification|degree|university|college|school)\b',
                    r'\b(bachelor|master|phd|b\.?s\.?|m\.?s\.?|m\.?a\.?)\b'
                ],
                'experience': [
                    r'\b(experience|employment|work|professional|career|history)\b',
                    r'\b(job|position|role|title)\b'
                ],
                'skills': [
                    r'\b(skills|competencies|technical|abilities|expertise|proficient)\b',
                    r'\b(programming|languages|software|tools)\b'
                ],
                'projects': [
                    r'\b(projects|portfolio|achievements|accomplishments)\b'
                ],
                'summary': [
                    r'\b(summary|profile|objective|about|overview)\b'
                ]
            }
            
            current_section = None
            section_content = []
            
            for i, line in enumerate(lines):
                line_lower = line.lower()
                
                # Check if this line is a section header
                found_section = None
                max_score = 0
                
                for section, patterns in section_patterns.items():
                    score = 0
                    for pattern in patterns:
                        matches = re.findall(pattern, line_lower)
                        if matches:
                            # Higher score for exact matches and standalone headers
                            if len(line.split()) <= 3:  # Short line, likely a header
                                score += 3
                            else:
                                score += 1
                    
                    if score > max_score:
                        max_score = score
                        found_section = section
                
                # Consider it a section header if score is high enough
                if max_score >= 2 or (max_score >= 1 and len(line.split()) <= 3):
                    # Save previous section content
                    if current_section and section_content:
                        sections[current_section].append('\n'.join(section_content))
                    
                    # Start new section
                    current_section = found_section
                    section_content = []
                elif current_section and line.strip():
                    section_content.append(line.strip())
                else:
                    # If no section detected yet, try to infer from content
                    if not current_section:
                        if re.search(r'\b(university|college|degree|bachelor|master)\b', line_lower):
                            current_section = 'education'
                            section_content = [line.strip()]
                        elif re.search(r'\b(company|inc\.|corp\.|ltd\.|manager|developer|analyst)\b', line_lower):
                            current_section = 'experience'
                            section_content = [line.strip()]
                        elif re.search(r'\b(python|java|sql|excel|programming)\b', line_lower):
                            current_section = 'skills'
                            section_content = [line.strip()]
            
            # Don't forget the last section
            if current_section and section_content:
                sections[current_section].append('\n'.join(section_content))
            
            # Post-process to find missed content using keyword-based detection
            full_text_lower = text.lower()
            
            # Education keywords
            if not sections['education']:
                education_content = self._extract_by_keywords(
                    text, 
                    ['university', 'college', 'degree', 'bachelor', 'master', 'phd', 'gpa', 'graduated']
                )
                if education_content:
                    sections['education'] = [education_content]
            
            # Skills keywords
            if not sections['skills']:
                skills_content = self._extract_by_keywords(
                    text,
                    ['python', 'java', 'sql', 'excel', 'programming', 'software', 'technical', 'proficient']
                )
                if skills_content:
                    sections['skills'] = [skills_content]
            
            # Extract contact information
            contact_info = self._extract_contact_info(text)
            if contact_info:
                sections['contact'] = contact_info
            
        except Exception as e:
            st.warning(f"Section extraction error: {str(e)}")
        
        return sections
    
    def _extract_by_keywords(self, text, keywords):
        """Extract content around specific keywords"""
        sentences = re.split(r'[.!?\n]+', text)
        relevant_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword.lower() in sentence.lower() for keyword in keywords):
                relevant_sentences.append(sentence)
        
        return '\n'.join(relevant_sentences[:5])  # Limit to 5 most relevant sentences
    
    def _extract_contact_info(self, text):
        """Extract contact information with improved patterns"""
        contact_info = []
        
        # Email patterns
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        
        # Phone patterns (multiple formats)
        phone_patterns = [
            r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b',
            r'\b\d{3}[-.]\d{3}[-.]\d{4}\b',
            r'\b\(\d{3}\)\s*\d{3}[-.]\d{4}\b'
        ]
        
        phones = []
        for pattern in phone_patterns:
            matches = re.findall(pattern, text)
            if isinstance(matches[0], tuple) if matches else False:
                phones.extend(['-'.join(match) for match in matches])
            else:
                phones.extend(matches)
        
        # LinkedIn and other social profiles
        social_patterns = [
            r'linkedin\.com/in/[\w-]+',
            r'github\.com/[\w-]+',
            r'twitter\.com/[\w-]+'
        ]
        
        social_profiles = []
        for pattern in social_patterns:
            matches = re.findall(pattern, text.lower())
            social_profiles.extend(matches)
        
        # Combine all contact info
        if emails:
            contact_info.extend(emails)
        if phones:
            contact_info.extend(list(set(phones)))  # Remove duplicates
        if social_profiles:
            contact_info.extend(social_profiles)
        
        return contact_info
