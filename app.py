import os
import sys
import traceback

# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
try:
    from src.resume_processor import ResumeProcessor
    from src.job_analyzer import JobAnalyzer
    from src.ats_classifier import ATSClassifier
    from src.chatbot import ResumeOptimizationChatbot
except Exception as e:
    st.error(f"Error loading modules: {str(e)}")
    st.code(traceback.format_exc())
    sys.exit(1)

def main():
    try:
        st.set_page_config(
            page_title="ASA ATS Resume Classifier & Optimizer",
            page_icon="📄",
            layout="wide"
        )
        
        st.title("ASA ATS Resume Classifier & Optimizer")
        st.markdown("*Optimize your resume for Applicant Tracking Systems (ATS)*")
        
        # Instructions
        with st.expander("📋 How to use this tool", expanded=False):
            st.markdown("""
            1. **Upload your resume** in PDF, DOCX, or TXT format
            2. **Paste the job description** you're applying for
            3. **Get instant analysis** including ATS compatibility score
            4. **Review suggestions** to improve your resume
            """)
        
        # File Upload Section
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📄 Upload Resume")
            resume_file = st.file_uploader(
                "Choose your resume file", 
                type=["pdf", "docx", "txt"],
                help="Supported formats: PDF, DOCX, TXT (Max 200MB)"
            )
            
            if resume_file:
                st.success(f"✅ File uploaded: {resume_file.name} ({resume_file.size} bytes)")
        
        with col2:
            st.subheader("💼 Job Description")
            job_desc = st.text_area(
                "Paste the job description here",
                height=200,
                help="Copy and paste the complete job description from the job posting"
            )
            
            if job_desc:
                word_count = len(job_desc.split())
                st.info(f"📊 Job description: {word_count} words")
        
        # Analysis Section
        if resume_file and job_desc:
            if st.button("🔍 Analyze Resume", type="primary"):
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Initialize components
                    status_text.text("Initializing analysis components...")
                    progress_bar.progress(10)
                    
                    resume_processor = ResumeProcessor()
                    job_analyzer = JobAnalyzer()
                    ats_classifier = ATSClassifier()
                    chatbot = ResumeOptimizationChatbot()
                    
                    # Process resume
                    status_text.text("Extracting text from resume...")
                    progress_bar.progress(30)
                    
                    resume_text = resume_processor.extract_text(resume_file)
                    
                    if not resume_text:
                        st.error("❌ Could not extract text from the resume. Please check the file format and try again.")
                        return
                    
                    # Extract keywords
                    status_text.text("Analyzing job description...")
                    progress_bar.progress(50)
                    
                    keywords = job_analyzer.extract_keywords(job_desc)
                    
                    # Calculate scores
                    status_text.text("Calculating ATS compatibility...")
                    progress_bar.progress(70)
                    
                    ats_score = ats_classifier.get_ats_score(resume_text, job_desc)
                    matching_keywords = job_analyzer.get_matching_keywords(resume_text, keywords)
                    missing_keywords = job_analyzer.get_missing_keywords(resume_text, keywords)
                    
                    # Extract resume sections
                    status_text.text("Analyzing resume structure...")
                    progress_bar.progress(85)
                    
                    sections = resume_processor.extract_sections(resume_text)
                    
                    # Generate detailed breakdown
                    status_text.text("Calculating detailed match breakdown...")
                    progress_bar.progress(90)
                    
                    detailed_breakdown = ats_classifier.get_detailed_match_breakdown(resume_text, job_desc, sections)
                    
                    # Generate suggestions
                    status_text.text("Generating personalized suggestions...")
                    progress_bar.progress(95)
                    
                    suggestions = chatbot.get_suggestions(resume_text, job_desc, missing_keywords, sections)
                    
                    # Complete
                    progress_bar.progress(100)
                    status_text.text("Analysis complete!")
                    
                    # Clear progress indicators
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Display Results
                    st.header("📊 Analysis Results")
                    
                    # Overall ATS Score
                    st.subheader("📊 Overall ATS Compatibility")
                    
                    score_col1, score_col2 = st.columns([2, 1])
                    
                    with score_col1:
                        if detailed_breakdown['overall_score'] >= 80:
                            st.success(f"🎯 **Overall Score: {detailed_breakdown['overall_score']:.1f}%**")
                            st.write("Excellent! Your resume is well-optimized for this position.")
                        elif detailed_breakdown['overall_score'] >= 60:
                            st.warning(f"⚠️ **Overall Score: {detailed_breakdown['overall_score']:.1f}%**")
                            st.write("Good foundation, but there's room for improvement.")
                        else:
                            st.error(f"❌ **Overall Score: {detailed_breakdown['overall_score']:.1f}%**")
                            st.write("Needs significant optimization to pass ATS screening.")
                    
                    with score_col2:
                        match_rate = (len(matching_keywords) / len(keywords) * 100) if keywords else 0
                        st.metric("Keyword Match", f"{match_rate:.1f}%")
                    
                    # Detailed Match Breakdown
                    st.subheader("🔍 Detailed Match Analysis")
                    
                    breakdown_cols = st.columns(5)
                    breakdown_items = [
                        ("Skills", detailed_breakdown['skills_match'], "🛠️"),
                        ("Experience", detailed_breakdown['experience_match'], "💼"),
                        ("Education", detailed_breakdown['education_match'], "🎓"),
                        ("Format", detailed_breakdown['format_match'], "📝"),
                        ("Keywords", detailed_breakdown['keyword_match'], "🔑")
                    ]
                    
                    for i, (category, score, icon) in enumerate(breakdown_items):
                        with breakdown_cols[i]:
                            if score >= 80:
                                st.success(f"{icon} **{category}**\n{score:.1f}%")
                            elif score >= 60:
                                st.warning(f"{icon} **{category}**\n{score:.1f}%")
                            else:
                                st.error(f"{icon} **{category}**\n{score:.1f}%")
                    
                    # Keywords Analysis
                    st.subheader("🔑 Keyword Analysis")
                    
                    kw_col1, kw_col2 = st.columns(2)
                    
                    with kw_col1:
                        st.markdown("**✅ Matching Keywords**")
                        if matching_keywords:
                            # Show matching keywords in expandable format
                            with st.expander(f"View {len(matching_keywords)} matching keywords", expanded=True):
                                for kw in matching_keywords:
                                    st.success(f"• {kw}")
                        else:
                            st.info("No matching keywords found.")
                    
                    with kw_col2:
                        st.markdown("**❌ Missing Keywords**")
                        if missing_keywords:
                            # Show first 5 missing keywords
                            for kw in missing_keywords[:5]:
                                st.error(f"• {kw}")
                            
                            # Make remaining missing keywords expandable and clickable
                            if len(missing_keywords) > 5:
                                with st.expander(f"View {len(missing_keywords) - 5} more missing keywords", expanded=False):
                                    remaining_keywords = missing_keywords[5:]
                                    
                                    # Create clickable buttons for each missing keyword
                                    for i, kw in enumerate(remaining_keywords):
                                        col1, col2 = st.columns([3, 1])
                                        with col1:
                                            st.error(f"• {kw}")
                                        with col2:
                                            if st.button("💡 Tips", key=f"tip_{i}", help=f"Get tips for adding {kw}"):
                                                st.info(f"**How to add '{kw}' to your resume:**\n"
                                                        f"• Look for projects where you used {kw}\n"
                                                        f"• Add it to your skills section if relevant\n"
                                                        f"• Mention it in job descriptions where applicable")
                        else:
                            st.success("All important keywords are present!")
                    
                    # Resume Sections Analysis
                    st.subheader("📋 Resume Structure Analysis")
                    
                    # Display sections in a more organized way
                    section_cols = st.columns(3)
                    section_groups = [
                        ['experience', 'skills'],
                        ['education', 'projects'],
                        ['contact', 'summary']
                    ]
                    
                    for col_idx, section_group in enumerate(section_groups):
                        with section_cols[col_idx]:
                            for section_name in section_group:
                                section_content = sections.get(section_name, [])
                                if section_content and any(content.strip() for content in section_content):
                                    st.success(f"✅ {section_name.title()}")
                                    # Show preview of content
                                    preview = section_content[0][:100] + "..." if section_content[0] and len(section_content[0]) > 100 else section_content[0]
                                    if preview:
                                        st.caption(preview)
                                else:
                                    st.error(f"❌ {section_name.title()}")
                                    st.caption("Section not detected or empty")
                    
                    # AI Optimization Assistant
                    st.subheader("🤖 AI Optimization Assistant")
                    
                    if suggestions:
                        st.markdown("*I've analyzed your resume and have some personalized recommendations:*")
                        
                        for i, suggestion in enumerate(suggestions, 1):
                            # Make suggestions more conversational and interactive
                            with st.container():
                                st.markdown(f"**💬 Suggestion {i}:**")
                                st.info(suggestion)
                                
                                # Add interactive elements for some suggestions
                                if "missing" in suggestion.lower() and "skills" in suggestion.lower():
                                    if st.button(f"Show me how to add these skills", key=f"skills_help_{i}"):
                                        st.success("**Here's how to add missing skills:**\n"
                                                  "1. Review your past projects and identify where you used these skills\n"
                                                  "2. Add them to a dedicated 'Technical Skills' section\n"
                                                  "3. Incorporate them naturally into your job descriptions\n"
                                                  "4. Consider getting certifications for skills you want to develop")
                                
                                elif "section" in suggestion.lower():
                                    if st.button(f"Get section improvement tips", key=f"section_help_{i}"):
                                        st.success("**Section improvement tips:**\n"
                                                  "• Use strong action verbs (developed, managed, led)\n"
                                                  "• Include quantifiable results (increased by 25%)\n"
                                                  "• Keep descriptions concise but impactful\n"
                                                  "• Tailor content to match job requirements")
                                
                                st.markdown("---")
                    else:
                        st.success("🎉 Great job! Your resume is well-optimized for this position. "
                                  "Just make sure to customize it for each specific job application.")
                    
                    # Download section
                    st.subheader("📥 Export Results")
                    
                    # Create a summary report
                    report = f"""
# ATS Resume Analysis Report

## Overall Score: {ats_score:.1f}%

## Keyword Analysis:
- Total Keywords: {len(keywords)}
- Matching Keywords: {len(matching_keywords)}
- Missing Keywords: {len(missing_keywords)}

### Matching Keywords:
{', '.join(matching_keywords) if matching_keywords else 'None'}

### Missing Keywords:
{', '.join(missing_keywords) if missing_keywords else 'None'}

## Suggestions:
{chr(10).join([f'{i+1}. {s}' for i, s in enumerate(suggestions)])}
                    """
                    
                    st.download_button(
                        label="📄 Download Analysis Report",
                        data=report,
                        file_name=f"ats_analysis_{resume_file.name.split('.')[0]}.txt",
                        mime="text/plain"
                    )
                    
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Error during analysis: {str(e)}")
                    
                    with st.expander("🔧 Technical Details", expanded=False):
                        st.code(traceback.format_exc())
                    
                    st.info("💡 **Troubleshooting tips:**")
                    st.markdown("""
                    - Make sure your resume file is not corrupted
                    - Try uploading a different file format
                    - Ensure the job description is complete
                    - Check that all dependencies are installed
                    """)
        
        elif resume_file and not job_desc:
            st.info("📝 Please paste the job description to continue with the analysis.")
        elif job_desc and not resume_file:
            st.info("📄 Please upload your resume to continue with the analysis.")
        else:
            st.info("👆 Please upload your resume and paste the job description to get started.")
            
    except Exception as e:
        st.error(f"❌ Application error: {str(e)}")
        
        with st.expander("🔧 Technical Details", expanded=False):
            st.code(traceback.format_exc())
        
        st.info("🔄 Please refresh the page and try again.")

if __name__ == "__main__":
    main()
