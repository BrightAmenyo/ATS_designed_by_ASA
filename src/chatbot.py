import spacy
import re
import streamlit as st

class ResumeOptimizationChatbot:
    def __init__(self):
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            st.warning("SpaCy model not found. Some chatbot features may be limited.")
            self.nlp = None
        
    def get_suggestions(self, resume_text, job_description, missing_keywords, resume_sections=None):
        """Generate focused, conversational optimization suggestions"""
        suggestions = []
        
        if not resume_text or not job_description:
            return ["I need both your resume and the job description to provide personalized suggestions."]
        
        try:
            # Analyze the most critical areas first
            priority_issues = self._identify_priority_issues(resume_text, job_description, missing_keywords, resume_sections)
            
            # Generate conversational suggestions based on priority
            if priority_issues['missing_keywords'] and len(missing_keywords) > 5:
                suggestions.append(
                    f"I noticed you're missing {len(missing_keywords)} key skills from the job posting. "
                    f"Would you like me to help you identify the top 3 most important ones to add first?"
                )
            elif priority_issues['missing_keywords']:
                top_missing = missing_keywords[:3]
                suggestions.append(
                    f"Your resume could benefit from highlighting these skills: {', '.join(top_missing)}. "
                    f"Do you have experience with any of these that we could emphasize?"
                )
            
            if priority_issues['weak_sections']:
                section_name = priority_issues['weak_sections'][0]
                suggestions.append(
                    f"Your {section_name} section could use some strengthening. "
                    f"Would you like specific tips on how to improve this section?"
                )
            
            if priority_issues['format_issues']:
                suggestions.append(
                    "I see some formatting opportunities that could make your resume more ATS-friendly. "
                    "Shall we work on optimizing the structure and layout?"
                )
            
            if priority_issues['content_issues']:
                suggestions.append(
                    "Your experience descriptions could be more impactful. "
                    "Would you like help rewriting them with stronger action verbs and quantifiable results?"
                )
            
            # If no major issues, provide encouragement with minor tweaks
            if not any(priority_issues.values()):
                suggestions.append(
                    "Your resume looks quite strong overall! There are just a few minor tweaks we could make. "
                    "Would you like me to suggest some final polish touches?"
                )
            
            # Limit to 2-3 focused suggestions
            return suggestions[:3] if suggestions else [
                "Your resume is well-structured! Consider tailoring it more specifically to this job posting."
            ]
            
        except Exception as e:
            st.warning(f"Suggestion generation error: {str(e)}")
            return ["I'm having trouble analyzing your resume right now. Please try again."]
    
    def _identify_priority_issues(self, resume_text, job_description, missing_keywords, resume_sections):
        """Identify the most critical issues to address first"""
        issues = {
            'missing_keywords': False,
            'weak_sections': [],
            'format_issues': False,
            'content_issues': False
        }
        
        try:
            # Check for missing keywords (high priority)
            if missing_keywords and len(missing_keywords) > 3:
                issues['missing_keywords'] = True
            
            # Check for weak or missing sections
            if resume_sections:
                critical_sections = ['experience', 'skills', 'education']
                for section in critical_sections:
                    if not resume_sections.get(section) or not resume_sections[section][0].strip():
                        issues['weak_sections'].append(section)
            
            # Check format issues
            format_score = self._evaluate_format_score(resume_text)
            if format_score < 0.6:
                issues['format_issues'] = True
            
            # Check content issues
            if not re.search(r'\d+%|\d+\s*(dollars?|million|thousand)', resume_text.lower()):
                issues['content_issues'] = True
            
        except Exception as e:
            st.warning(f"Priority analysis error: {str(e)}")
        
        return issues
    
    def _evaluate_format_score(self, resume_text):
        """Quick format evaluation for priority assessment"""
        score = 1.0
        
        # Check for basic structure elements
        if not re.search(r'\b(experience|work|employment)\b', resume_text.lower()):
            score -= 0.3
        if not re.search(r'\b(education|degree|university)\b', resume_text.lower()):
            score -= 0.3
        if not re.search(r'\b(skills|technical|programming)\b', resume_text.lower()):
            score -= 0.3
        if not re.search(r'[\u2022\-\*]', resume_text):  # No bullet points
            score -= 0.2
        
        return max(0, score)
    
    def _analyze_format(self, resume_text):
        """Analyze resume format and provide suggestions"""
        suggestions = []
        
        # Check for proper section headers
        if not re.search(r'\b(experience|work|employment)\b', resume_text.lower()):
            suggestions.append("Add a clear 'Experience' section header")
        
        if not re.search(r'\b(education|academic)\b', resume_text.lower()):
            suggestions.append("Add a clear 'Education' section header")
        
        if not re.search(r'\b(skills|expertise|competencies)\b', resume_text.lower()):
            suggestions.append("Add a clear 'Skills' section header")
        
        # Check for contact information
        if not re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', resume_text):
            suggestions.append("Include your email address in the contact section")
        
        if not re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', resume_text):
            suggestions.append("Add your phone number in the contact section")
        
        # Check for proper spacing
        if '\n\n' not in resume_text:
            suggestions.append("Improve readability by adding proper spacing between sections")
        
        return suggestions
    
    def _analyze_content(self, resume_text, job_description):
        """Analyze resume content and provide suggestions"""
        suggestions = []
        
        if not resume_text:
            return suggestions
            
        try:
            # Check for passive voice using simple patterns
            passive_indicators = ['was', 'were', 'been', 'being']
            if any(indicator in resume_text.lower() for indicator in passive_indicators):
                suggestions.append("Consider using active voice instead of passive voice in your descriptions")
            
            # Check for action verbs at the beginning of bullet points
            bullet_points = re.findall(r'[•\-\*]\s*([^\n]+)', resume_text)
            weak_starts = 0
            for point in bullet_points:
                if point.strip():
                    first_word = point.strip().split()[0].lower()
                    if first_word not in self._get_action_verbs():
                        weak_starts += 1
            
            if weak_starts > len(bullet_points) * 0.5:  # More than half start weakly
                suggestions.append("Start bullet points with strong action verbs (e.g., 'Developed', 'Managed', 'Led')")
            
            # Check for quantifiable achievements
            has_numbers = bool(re.search(r'\d+%|\d+\s*(dollars?|usd|\$|million|thousand)', resume_text.lower()))
            has_metrics = bool(re.search(r'\d+\s*(years?|months?|projects?|clients?|users?)', resume_text.lower()))
            
            if not (has_numbers or has_metrics):
                suggestions.append("Add quantifiable achievements (e.g., '25% increase', '$1M revenue', '50+ clients')")
            
            # Check for industry keywords alignment with job description
            if job_description:
                job_words = set(job_description.lower().split())
                resume_words = set(resume_text.lower().split())
                common_words = job_words.intersection(resume_words)
                
                if len(common_words) < len(job_words) * 0.3:  # Less than 30% overlap
                    suggestions.append("Incorporate more keywords from the job description into your resume")
            
        except Exception as e:
            st.warning(f"Content analysis error: {str(e)}")
        
        return suggestions
    
    def _analyze_sections(self, resume_text):
        """Analyze individual resume sections"""
        suggestions = []
        
        # Experience section analysis
        experience_section = re.search(
            r'experience(.*?)(?=education|skills|$)', 
            resume_text.lower(), 
            re.DOTALL
        )
        if experience_section:
            exp_text = experience_section.group(1)
            
            # Check for dates
            if not re.search(r'\b(19|20)\d{2}\b', exp_text):
                suggestions.append("Include dates for all work experiences")
            
            # Check for company names
            if not re.search(r'(?:inc\.|corp\.|ltd\.|company|technologies)', exp_text.lower()):
                suggestions.append("Ensure company names are clearly mentioned")
        
        # Education section analysis
        education_section = re.search(
            r'education(.*?)(?=experience|skills|$)', 
            resume_text.lower(), 
            re.DOTALL
        )
        if education_section:
            edu_text = education_section.group(1)
            
            # Check for degree information
            if not re.search(r'(?:bachelor|master|phd|degree)', edu_text.lower()):
                suggestions.append("Specify your degree type in the education section")
            
            # Check for graduation date
            if not re.search(r'\b(19|20)\d{2}\b', edu_text):
                suggestions.append("Include graduation dates in the education section")
        
        return suggestions
    
    def _get_action_verbs(self):
        """Return a set of strong action verbs for resume bullet points"""
        return {
            'achieved', 'developed', 'implemented', 'created', 'managed',
            'led', 'designed', 'analyzed', 'improved', 'increased',
            'decreased', 'reduced', 'negotiated', 'coordinated', 'supervised',
            'trained', 'mentored', 'launched', 'executed', 'streamlined'
        }
