import os
import sys
import traceback
import json
import psutil
from datetime import datetime
from pathlib import Path

# Add the project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
from streamlit_card import card

try:
    from src.resume_processor import ResumeProcessor
    from src.job_analyzer import JobAnalyzer
    from src.ats_classifier import ATSClassifier
    from src.chatbot import ResumeOptimizationChatbot
except Exception as e:
    st.error(f"Error loading modules: {str(e)}")
    st.code(traceback.format_exc())
    sys.exit(1)

# Initialize session state
if 'analyzed_resumes' not in st.session_state:
    st.session_state.analyzed_resumes = 0
if 'total_ats_score' not in st.session_state:
    st.session_state.total_ats_score = 0
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

def get_folder_stats():
    """Get statistics about the ASA folder"""
    folder_path = Path(".")
    total_size = 0
    file_count = 0
    critical_files = ['app.py', 'dashboard_app.py', 'requirements.txt']
    critical_count = 0
    
    for file_path in folder_path.rglob("*"):
        if file_path.is_file():
            file_count += 1
            total_size += file_path.stat().st_size
            if file_path.name in critical_files:
                critical_count += 1
    
    return {
        'total_size_mb': round(total_size / (1024 * 1024), 2),
        'file_count': file_count,
        'critical_count': critical_count
    }

def get_file_explorer_data():
    """Get file explorer data with status indicators"""
    folder_path = Path(".")
    files_data = []
    
    # Define file categories
    critical_files = {
        'app.py': 'critical',
        'dashboard_app.py': 'critical', 
        'requirements.txt': 'critical',
        'README.md': 'important'
    }
    
    redundant_files = {
        'flask_app.py': 'redundant',
        'simple_app.py': 'redundant',
        'minimal.py': 'redundant',
        '.DS_Store': 'redundant',
        'Resume.csv': 'archive',
        'Resume_csv_Phase_2_Group_one.ipynb': 'archive'
    }
    
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
            
            # Determine status
            if file_path.name in critical_files:
                status = critical_files[file_path.name]
            elif file_path.name in redundant_files:
                status = redundant_files[file_path.name]
            else:
                status = 'normal'
            
            files_data.append({
                'name': file_path.name,
                'size_mb': size_mb,
                'status': status,
                'modified': datetime.fromtimestamp(file_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
            })
    
    return sorted(files_data, key=lambda x: x['size_mb'], reverse=True)

def render_sidebar():
    """Render the sidebar navigation"""
    with st.sidebar:
        st.image("https://via.placeholder.com/150x50/2E86C1/FFFFFF?text=ASA+ATS", width=150)
        
        selected = option_menu(
            menu_title="Navigation",
            options=["📊 Dashboard", "📄 Upload Resume", "💼 Job Analysis", "📈 Reports", "🗂️ File Manager", "⚙️ Settings"],
            icons=["speedometer2", "cloud-upload", "briefcase", "graph-up", "folder", "gear"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#fafafa"},
                "icon": {"color": "#2E86C1", "font-size": "18px"}, 
                "nav-link": {"font-size": "16px", "text-align": "left", "margin":"0px", "--hover-color": "#eee"},
                "nav-link-selected": {"background-color": "#2E86C1"},
            }
        )
        
        # Quick stats in sidebar
        st.markdown("---")
        st.subheader("📊 Quick Stats")
        
        stats = get_folder_stats()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Files", stats['file_count'])
        with col2:
            st.metric("Size (MB)", stats['total_size_mb'])
        
        st.metric("Analyzed", st.session_state.analyzed_resumes)
        
        if st.session_state.analyzed_resumes > 0:
            avg_score = st.session_state.total_ats_score / st.session_state.analyzed_resumes
            st.metric("Avg ATS Score", f"{avg_score:.1f}%")
    
    return selected

def render_top_bar():
    """Render the top navigation bar"""
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        st.title("🎯 ASA ATS Dashboard")
        st.caption("Advanced Resume Analysis & Optimization System")
    
    with col2:
        st.write("")  # Spacer
        if st.button("🌙" if not st.session_state.dark_mode else "☀️", help="Toggle Dark Mode"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
    
    with col3:
        st.write("")  # Spacer
        st.info("👤 Admin User")

def render_dashboard():
    """Render the main dashboard view"""
    st.header("📊 System Overview")
    
    # Key metrics cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📄 Resumes Analyzed",
            value=st.session_state.analyzed_resumes,
            delta=1 if st.session_state.analyzed_resumes > 0 else 0
        )
    
    with col2:
        avg_score = (st.session_state.total_ats_score / st.session_state.analyzed_resumes) if st.session_state.analyzed_resumes > 0 else 0
        st.metric(
            label="📈 Average ATS Score",
            value=f"{avg_score:.1f}%",
            delta=f"{avg_score-75:.1f}%" if avg_score > 0 else "0%"
        )
    
    with col3:
        stats = get_folder_stats()
        st.metric(
            label="💾 Storage Used",
            value=f"{stats['total_size_mb']} MB",
            delta=f"{stats['file_count']} files"
        )
    
    with col4:
        st.metric(
            label="🔧 System Status",
            value="Online",
            delta="Healthy"
        )
    
    st.markdown("---")
    
    # Charts section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Analysis Trends")
        if st.session_state.analysis_history:
            df = pd.DataFrame(st.session_state.analysis_history)
            fig = px.line(df, x='timestamp', y='ats_score', 
                         title="ATS Scores Over Time",
                         color_discrete_sequence=['#2E86C1'])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No analysis data yet. Upload and analyze resumes to see trends.")
    
    with col2:
        st.subheader("🎯 Score Distribution")
        if st.session_state.analysis_history:
            scores = [item['ats_score'] for item in st.session_state.analysis_history]
            fig = go.Figure(data=[go.Histogram(x=scores, nbinsx=10)])
            fig.update_layout(
                title="ATS Score Distribution",
                xaxis_title="ATS Score (%)",
                yaxis_title="Count",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No score data available yet.")

def render_upload_resume():
    """Render the resume upload interface"""
    st.header("📄 Resume Upload & Analysis")
    
    # Upload section with drag and drop
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📤 Upload Resume")
        resume_file = st.file_uploader(
            "Drag and drop your resume here or click to browse",
            type=["pdf", "docx", "txt"],
            help="Supported formats: PDF, DOCX, TXT (Max 200MB)"
        )
        
        if resume_file:
            st.success(f"✅ File uploaded: {resume_file.name}")
            
            # File preview
            with st.expander("📋 File Details"):
                st.write(f"**Filename:** {resume_file.name}")
                st.write(f"**Size:** {resume_file.size:,} bytes")
                st.write(f"**Type:** {resume_file.type}")
    
    with col2:
        st.subheader("📊 Upload Stats")
        st.metric("Files Uploaded Today", st.session_state.analyzed_resumes)
        st.metric("Success Rate", "100%" if st.session_state.analyzed_resumes > 0 else "0%")
    
    # Job description section
    st.subheader("💼 Job Description")
    job_desc = st.text_area(
        "Paste the job description here",
        height=200,
        help="Copy and paste the complete job description from the job posting",
        placeholder="Enter the job description you want to match against..."
    )
    
    if job_desc:
        word_count = len(job_desc.split())
        st.info(f"📊 Job description: {word_count} words")
    
    # Analysis button
    if resume_file and job_desc:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔍 Run ATS Analysis", type="primary", use_container_width=True):
                run_analysis(resume_file, job_desc)

def run_analysis(resume_file, job_desc):
    """Run the ATS analysis with progress tracking"""
    progress_container = st.container()
    
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Initialize components
            status_text.text("🔧 Initializing analysis components...")
            progress_bar.progress(10)
            
            resume_processor = ResumeProcessor()
            job_analyzer = JobAnalyzer()
            ats_classifier = ATSClassifier()
            chatbot = ResumeOptimizationChatbot()
            
            # Process resume
            status_text.text("📄 Extracting text from resume...")
            progress_bar.progress(30)
            
            resume_text = resume_processor.extract_text(resume_file)
            
            if not resume_text:
                st.error("❌ Could not extract text from the resume. Please check the file format and try again.")
                return
            
            # Extract keywords
            status_text.text("🔍 Analyzing job description...")
            progress_bar.progress(50)
            
            keywords = job_analyzer.extract_keywords(job_desc)
            
            # Calculate scores
            status_text.text("📊 Calculating ATS compatibility...")
            progress_bar.progress(70)
            
            ats_score = ats_classifier.get_ats_score(resume_text, job_desc)
            matching_keywords = job_analyzer.get_matching_keywords(resume_text, keywords)
            missing_keywords = job_analyzer.get_missing_keywords(resume_text, keywords)
            
            # Get suggestions
            status_text.text("💡 Generating optimization suggestions...")
            progress_bar.progress(90)
            
            suggestions = chatbot.get_suggestions(resume_text, job_desc, missing_keywords)
            
            # Complete
            progress_bar.progress(100)
            status_text.text("✅ Analysis complete!")
            
            # Update session state
            st.session_state.analyzed_resumes += 1
            st.session_state.total_ats_score += ats_score
            st.session_state.analysis_history.append({
                'timestamp': datetime.now(),
                'ats_score': ats_score,
                'filename': resume_file.name
            })
            
            # Display results
            display_analysis_results(ats_score, matching_keywords, missing_keywords, suggestions, resume_file.name)
            
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Error during analysis: {str(e)}")

def display_analysis_results(ats_score, matching_keywords, missing_keywords, suggestions, filename):
    """Display analysis results in a modern format"""
    st.markdown("---")
    st.header("📊 Analysis Results")
    
    # Score display with color coding
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Color-coded score
        if ats_score >= 80:
            score_color = "🟢"
            score_status = "Excellent"
        elif ats_score >= 60:
            score_color = "🟡"
            score_status = "Good"
        else:
            score_color = "🔴"
            score_status = "Needs Improvement"
        
        st.markdown(f"""
        <div style="text-align: center; padding: 20px; border-radius: 10px; background-color: #f0f2f6;">
            <h1 style="color: #2E86C1; margin: 0;">{score_color} {ats_score:.1f}%</h1>
            <h3 style="margin: 5px 0;">{score_status}</h3>
            <p style="margin: 0;">ATS Compatibility Score</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Keywords analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("✅ Matching Keywords")
        if matching_keywords:
            for keyword in matching_keywords[:10]:  # Show top 10
                st.success(f"✓ {keyword}")
        else:
            st.info("No matching keywords found")
    
    with col2:
        st.subheader("❌ Missing Keywords")
        if missing_keywords:
            for keyword in missing_keywords[:10]:  # Show top 10
                st.error(f"✗ {keyword}")
        else:
            st.success("All keywords found!")
    
    # Suggestions
    st.subheader("💡 Optimization Suggestions")
    for i, suggestion in enumerate(suggestions[:5], 1):
        st.info(f"**{i}.** {suggestion}")
    
    # Export button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        report_data = generate_report(ats_score, matching_keywords, missing_keywords, suggestions, filename)
        st.download_button(
            label="📥 Download Analysis Report",
            data=report_data,
            file_name=f"ats_analysis_{filename.split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True
        )

def generate_report(ats_score, matching_keywords, missing_keywords, suggestions, filename):
    """Generate a detailed analysis report"""
    report = f"""
# ATS Resume Analysis Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Resume: {filename}

## Overall Score: {ats_score:.1f}%

## Keyword Analysis:
- Total Matching Keywords: {len(matching_keywords)}
- Total Missing Keywords: {len(missing_keywords)}

### Matching Keywords:
{chr(10).join([f'✓ {k}' for k in matching_keywords]) if matching_keywords else 'None'}

### Missing Keywords:
{chr(10).join([f'✗ {k}' for k in missing_keywords]) if missing_keywords else 'None'}

## Optimization Suggestions:
{chr(10).join([f'{i+1}. {s}' for i, s in enumerate(suggestions)])}

---
Generated by ASA ATS Dashboard System
    """
    return report

def render_file_manager():
    """Render the file manager interface"""
    st.header("🗂️ File Manager")
    st.caption("Manage files in your ASA folder with smart categorization")
    
    # File explorer
    files_data = get_file_explorer_data()
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    with col1:
        status_filter = st.selectbox("Filter by Status", ["All", "critical", "important", "normal", "redundant", "archive"])
    with col2:
        sort_by = st.selectbox("Sort by", ["Size (Desc)", "Size (Asc)", "Name", "Modified"])
    with col3:
        st.metric("Total Files", len(files_data))
    
    # Apply filters
    if status_filter != "All":
        files_data = [f for f in files_data if f['status'] == status_filter]
    
    # File list with actions
    for file_data in files_data:
        col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 2])
        
        with col1:
            # Status indicator
            status_emoji = {
                'critical': '🔴',
                'important': '🟡', 
                'normal': '🟢',
                'redundant': '⚪',
                'archive': '📦'
            }
            st.write(f"{status_emoji.get(file_data['status'], '⚪')} **{file_data['name']}**")
        
        with col2:
            st.write(f"{file_data['size_mb']} MB")
        
        with col3:
            st.write(file_data['status'].title())
        
        with col4:
            if st.button("👁️", key=f"preview_{file_data['name']}", help="Preview"):
                st.info(f"Preview functionality for {file_data['name']} - Coming soon!")
        
        with col5:
            if file_data['status'] in ['redundant', 'archive']:
                if st.button(f"🗑️ Delete", key=f"delete_{file_data['name']}", help="Delete file"):
                    if st.checkbox(f"Confirm delete {file_data['name']}", key=f"confirm_{file_data['name']}"):
                        st.warning(f"Delete confirmation for {file_data['name']} - Feature coming soon!")

def render_reports():
    """Render the reports interface"""
    st.header("📈 Reports & Analytics")
    
    if not st.session_state.analysis_history:
        st.info("No analysis data available. Upload and analyze resumes to generate reports.")
        return
    
    # Report options
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Performance Metrics")
        df = pd.DataFrame(st.session_state.analysis_history)
        
        avg_score = df['ats_score'].mean()
        max_score = df['ats_score'].max()
        min_score = df['ats_score'].min()
        
        st.metric("Average Score", f"{avg_score:.1f}%")
        st.metric("Highest Score", f"{max_score:.1f}%")
        st.metric("Lowest Score", f"{min_score:.1f}%")
    
    with col2:
        st.subheader("📈 Trend Analysis")
        fig = px.line(df, x='timestamp', y='ats_score', 
                     title="ATS Score Trends",
                     color_discrete_sequence=['#2E86C1'])
        st.plotly_chart(fig, use_container_width=True)

def render_settings():
    """Render the settings interface"""
    st.header("⚙️ Settings")
    
    # Theme settings
    st.subheader("🎨 Appearance")
    col1, col2 = st.columns(2)
    
    with col1:
        dark_mode = st.checkbox("Dark Mode", value=st.session_state.dark_mode)
        if dark_mode != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_mode
            st.rerun()
    
    # System settings
    st.subheader("🔧 System Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        max_file_size = st.slider("Max File Size (MB)", 1, 500, 200)
    with col2:
        auto_save = st.checkbox("Auto-save Analysis Results", value=True)
    
    # Data management
    st.subheader("💾 Data Management")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Analysis History"):
            st.session_state.analysis_history = []
            st.session_state.analyzed_resumes = 0
            st.session_state.total_ats_score = 0
            st.success("Analysis history cleared!")
    
    with col2:
        if st.button("📥 Export All Data"):
            export_data = {
                'analysis_history': st.session_state.analysis_history,
                'stats': {
                    'analyzed_resumes': st.session_state.analyzed_resumes,
                    'total_ats_score': st.session_state.total_ats_score
                }
            }
            st.download_button(
                "Download Data",
                data=json.dumps(export_data, default=str, indent=2),
                file_name=f"ats_data_export_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json"
            )

def main():
    """Main application function"""
    try:
        # Page configuration
        st.set_page_config(
            page_title="ASA ATS Dashboard",
            page_icon="🎯",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Apply dark mode styling if enabled
        if st.session_state.dark_mode:
            st.markdown("""
            <style>
                .stApp {
                    background-color: #1e1e1e;
                    color: #ffffff;
                }
            </style>
            """, unsafe_allow_html=True)
        
        # Render sidebar navigation
        selected_page = render_sidebar()
        
        # Render top bar
        render_top_bar()
        
        # Render main content based on selection
        if selected_page == "📊 Dashboard":
            render_dashboard()
        elif selected_page == "📄 Upload Resume":
            render_upload_resume()
        elif selected_page == "💼 Job Analysis":
            render_upload_resume()  # Same as upload for now
        elif selected_page == "📈 Reports":
            render_reports()
        elif selected_page == "🗂️ File Manager":
            render_file_manager()
        elif selected_page == "⚙️ Settings":
            render_settings()
        
    except Exception as e:
        st.error(f"❌ Application error: {str(e)}")
        with st.expander("🔧 Technical Details", expanded=False):
            st.code(traceback.format_exc())

if __name__ == "__main__":
    main()
