import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import hashlib
import uuid
from datetime import datetime
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import plotly.express as px
import plotly.graph_objects as go
import io
import re

# Configure page
st.set_page_config(
    page_title="HireSense AI - Resume Screening",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
    st.session_state["user_email"] = None
    st.session_state["current_page"] = "dashboard"
    st.session_state["model_trained"] = False
    st.session_state["vectorizer"] = None
    st.session_state["classifier"] = None

def init_database():
    """Initialize SQLite database with necessary tables"""
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            name TEXT,
            created_at TEXT,
            last_login TEXT
        )
    ''')
    
    # Create resume_history table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS resume_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            job_title TEXT,
            job_description TEXT,
            results TEXT,
            created_at TEXT,
            FOREIGN KEY (user_email) REFERENCES users (email)
        )
    ''')
    
    conn.commit()
    conn.close()

def hash_password(password):
    """Hash password for secure storage"""
    salt = uuid.uuid4().hex
    hashed = hashlib.sha256(salt.encode() + password.encode()).hexdigest()
    return f"{salt}${hashed}"

def verify_password(stored_password, provided_password):
    """Verify password against stored hash"""
    salt, hashed = stored_password.split('$')
    return hashed == hashlib.sha256(salt.encode() + provided_password.encode()).hexdigest()

def register_user(email, password, name=""):
    """Register new user"""
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    
    cursor.execute("SELECT email FROM users WHERE email = ?", (email,))
    if cursor.fetchone():
        conn.close()
        return False, "Email already registered"
    
    hashed_password = hash_password(password)
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute(
        "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
        (email, hashed_password, name, current_time, current_time)
    )
    
    conn.commit()
    conn.close()
    return True, "Registration successful"

def authenticate_user(email, password):
    """Authenticate user login"""
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    
    cursor.execute("SELECT password FROM users WHERE email = ?", (email,))
    result = cursor.fetchone()
    
    if not result:
        conn.close()
        return False
    
    if verify_password(result[0], password):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("UPDATE users SET last_login = ? WHERE email = ?", (current_time, email))
        conn.commit()
        conn.close()
        return True
    
    conn.close()
    return False

@st.cache_data
def load_training_data():
    """Load and preprocess the training dataset"""
    try:
        df = pd.read_csv('UpdatedResumeDataSet.csv')
        
        # Clean the data
        df = df.dropna()
        df['Resume'] = df['Resume'].astype(str)
        df['Category'] = df['Category'].astype(str)
        
        # Basic text preprocessing
        df['Resume_clean'] = df['Resume'].apply(lambda x: re.sub(r'[^\w\s]', '', x.lower()))
        
        return df
    except Exception as e:
        st.error(f"Error loading training data: {str(e)}")
        return None

@st.cache_data
def train_model(df):
    """Train the classification model on the dataset"""
    try:
        # Prepare features and labels
        X = df['Resume_clean']
        y = df['Category']
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95
        )
        
        # Fit and transform
        X_tfidf = vectorizer.fit_transform(X)
        
        # Train classifier
        classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=20
        )
        
        classifier.fit(X_tfidf, y)
        
        return vectorizer, classifier, y.unique()
    except Exception as e:
        st.error(f"Error training model: {str(e)}")
        return None, None, None

def extract_text_from_pdf(uploaded_file):
    """Extract text from uploaded PDF file"""
    try:
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        
        return text.strip() if text else "No readable text found."
    
    except Exception as e:
        return f"Error extracting text: {str(e)}"

def preprocess_text(text):
    """Preprocess text for analysis"""
    # Remove special characters and convert to lowercase
    text = re.sub(r'[^\w\s]', '', str(text).lower())
    return text

def predict_category_and_similarity(resume_text, job_description, vectorizer, classifier, categories):
    """Predict category and calculate similarity to job description"""
    try:
        # Preprocess resume text
        clean_resume = preprocess_text(resume_text)
        
        # Predict category
        resume_tfidf = vectorizer.transform([clean_resume])
        predicted_category = classifier.predict(resume_tfidf)[0]
        category_probability = classifier.predict_proba(resume_tfidf)[0]
        
        # Calculate similarity to job description
        job_clean = preprocess_text(job_description)
        job_tfidf = vectorizer.transform([job_clean])
        
        similarity_score = cosine_similarity(resume_tfidf, job_tfidf)[0][0]
        
        # Get top category probabilities
        category_probs = dict(zip(categories, category_probability))
        sorted_categories = sorted(category_probs.items(), key=lambda x: x[1], reverse=True)
        
        return predicted_category, similarity_score, sorted_categories[:3]
    
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        return "Unknown", 0.0, []

def create_ranking_dataframe(filenames, similarity_scores, categories, category_probs):
    """Create a formatted dataframe of ranking results"""
    ranked_data = []
    
    for i, (filename, score, category, probs) in enumerate(zip(filenames, similarity_scores, categories, category_probs)):
        ranked_data.append({
            'Rank': i + 1,
            'Resume': filename,
            'Match Score': f"{score * 100:.1f}%",
            'Predicted Category': category,
            'Category Confidence': f"{max(probs.values()) * 100:.1f}%" if probs else "N/A",
            'Raw Score': round(score, 4)
        })
    
    # Sort by raw score (highest first)
    ranked_data.sort(key=lambda x: x['Raw Score'], reverse=True)
    
    # Update ranks after sorting
    for i, item in enumerate(ranked_data):
        item['Rank'] = i + 1
    
    return pd.DataFrame(ranked_data)

def save_to_history(job_title, job_description, results_df):
    """Save ranking results to user history"""
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results_json = results_df.to_json()
    
    cursor.execute(
        "INSERT INTO resume_history (user_email, job_title, job_description, results, created_at) VALUES (?, ?, ?, ?, ?)",
        (st.session_state["user_email"], job_title, job_description, results_json, current_time)
    )
    
    conn.commit()
    conn.close()

def show_login_page():
    """Display login and registration interface"""
    st.title("🤖 HireSense AI")
    st.subheader("Intelligent Resume Screening & Ranking System")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔐 Login")
        with st.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button("Login", use_container_width=True)
            
            if login_submitted:
                if authenticate_user(login_email, login_password):
                    st.session_state["authenticated"] = True
                    st.session_state["user_email"] = login_email
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Invalid credentials!")
    
    with col2:
        st.subheader("📝 Register")
        with st.form("register_form"):
            reg_email = st.text_input("Email", key="reg_email")
            reg_name = st.text_input("Full Name")
            reg_password = st.text_input("Password", type="password", key="reg_password")
            reg_confirm = st.text_input("Confirm Password", type="password")
            reg_submitted = st.form_submit_button("Register", use_container_width=True)
            
            if reg_submitted:
                if not reg_email or not reg_password:
                    st.error("Please fill all required fields")
                elif reg_password != reg_confirm:
                    st.error("Passwords don't match")
                else:
                    success, message = register_user(reg_email, reg_password, reg_name)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)

def show_model_training():
    """Show model training interface"""
    st.title("🧠 Model Training Dashboard")
    st.markdown("### Train AI model on your resume dataset")
    
    # Load training data
    with st.spinner("Loading training data..."):
        df = load_training_data()
    
    if df is not None:
        st.success(f"✅ Loaded {len(df)} resume records")
        
        # Show dataset statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Resumes", len(df))
        
        with col2:
            st.metric("Categories", df['Category'].nunique())
        
        with col3:
            st.metric("Avg Resume Length", f"{df['Resume'].str.len().mean():.0f} chars")
        
        # Show category distribution
        st.subheader("📊 Category Distribution")
        category_counts = df['Category'].value_counts()
        
        fig = px.pie(values=category_counts.values, names=category_counts.index, title="Resume Categories")
        st.plotly_chart(fig, use_container_width=True)
        
        # Train model button
        if st.button("🚀 Train AI Model", type="primary", use_container_width=True):
            with st.spinner("Training model... This may take a few minutes"):
                vectorizer, classifier, categories = train_model(df)
                
                if vectorizer is not None and classifier is not None:
                    st.session_state["vectorizer"] = vectorizer
                    st.session_state["classifier"] = classifier
                    st.session_state["categories"] = categories
                    st.session_state["model_trained"] = True
                    st.success("✅ Model trained successfully!")
                    
                    # Show model performance
                    st.subheader("📈 Model Performance")
                    
                    # Get predictions for evaluation
                    X = df['Resume_clean']
                    y = df['Category']
                    X_tfidf = vectorizer.transform(X)
                    y_pred = classifier.predict(X_tfidf)
                    
                    # Calculate accuracy
                    accuracy = (y_pred == y).mean()
                    st.metric("Training Accuracy", f"{accuracy * 100:.1f}%")
                    
                    # Show feature importance
                    feature_names = vectorizer.get_feature_names_out()
                    importances = classifier.feature_importances_
                    
                    # Get top features
                    top_indices = np.argsort(importances)[-20:]
                    top_features = [feature_names[i] for i in top_indices]
                    top_importances = [importances[i] for i in top_indices]
                    
                    fig = px.bar(
                        x=top_importances, 
                        y=top_features, 
                        orientation='h',
                        title="Top 20 Most Important Features"
                    )
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("❌ Model training failed!")

def show_main_dashboard():
    """Main dashboard for resume analysis"""
    if not st.session_state.get("model_trained", False):
        st.warning("⚠️ Please train the model first in the Model Training section!")
        return
    
    st.title("🤖 Resume Analysis Dashboard")
    st.markdown("### Upload resumes and job description to get AI-powered rankings")
    
    # Job information section
    st.subheader("📋 Job Information")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        job_title = st.text_input("Job Title", placeholder="e.g., Data Scientist")
        job_description = st.text_area(
            "Job Description", 
            height=200,
            placeholder="Paste the complete job description here..."
        )
    
    with col2:
        st.subheader("📁 Upload Resumes")
        uploaded_files = st.file_uploader(
            "Select PDF resumes",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload multiple PDF files to compare"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} files uploaded")
    
    # Process resumes
    if st.button("🔍 Analyze Resumes", type="primary", use_container_width=True):
        if not job_description or not uploaded_files:
            st.error("Please provide job description and upload at least one resume")
            return
        
        with st.spinner("🤖 Analyzing resumes..."):
            resume_texts = []
            filenames = []
            predicted_categories = []
            category_probabilities = []
            
            progress_bar = st.progress(0)
            
            for i, uploaded_file in enumerate(uploaded_files):
                progress_bar.progress((i + 1) / len(uploaded_files))
                text = extract_text_from_pdf(uploaded_file)
                
                if "Error" not in text and text != "No readable text found.":
                    resume_texts.append(text)
                    filenames.append(uploaded_file.name)
                    
                    # Get predictions
                    category, similarity, probs = predict_category_and_similarity(
                        text, job_description, 
                        st.session_state["vectorizer"], 
                        st.session_state["classifier"],
                        st.session_state["categories"]
                    )
                    
                    predicted_categories.append(category)
                    category_probabilities.append(dict(probs))
                else:
                    st.warning(f"⚠️ Could not process {uploaded_file.name}")
            
            progress_bar.empty()
            
            if not resume_texts:
                st.error("No valid resumes found to process")
                return
            
            # Calculate similarity scores
            similarity_scores = []
            for text in resume_texts:
                _, similarity, _ = predict_category_and_similarity(
                    text, job_description,
                    st.session_state["vectorizer"],
                    st.session_state["classifier"],
                    st.session_state["categories"]
                )
                similarity_scores.append(similarity)
            
            # Create results dataframe
            results_df = create_ranking_dataframe(
                filenames, similarity_scores, predicted_categories, category_probabilities
            )
            
            # Display results
            st.subheader("🏆 Ranking Results")
            st.dataframe(results_df[['Rank', 'Resume', 'Match Score', 'Predicted Category', 'Category Confidence']], hide_index=True)
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Match Scores")
                fig = px.bar(
                    results_df, 
                    x='Resume', 
                    y='Raw Score',
                    title="Resume Match Scores",
                    color='Raw Score',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("🎯 Category Distribution")
                category_counts = results_df['Predicted Category'].value_counts()
                fig = px.pie(values=category_counts.values, names=category_counts.index)
                st.plotly_chart(fig, use_container_width=True)
            
            # Download options
            st.subheader("📥 Export Results")
            col1, col2 = st.columns(2)
            
            with col1:
                csv_data = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv_data,
                    file_name="resume_rankings.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                summary = f"""HireSense AI - Resume Ranking Report
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Job Title: {job_title}
Total Resumes Analyzed: {len(results_df)}
Top Candidate: {results_df.iloc[0]['Resume']} ({results_df.iloc[0]['Match Score']})

Detailed Rankings:
{results_df[['Rank', 'Resume', 'Match Score', 'Predicted Category']].to_string(index=False)}
"""
                
                st.download_button(
                    label="📄 Download Report",
                    data=summary,
                    file_name="resume_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            # Save to history
            save_to_history(job_title or "Untitled Job", job_description, results_df)
            st.success("✅ Results saved to your history!")

def show_profile_page():
    """User profile management"""
    st.title("👤 User Profile")
    
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email = ?", (st.session_state["user_email"],))
    user_data = cursor.fetchone()
    conn.close()
    
    if not user_data:
        st.error("User data not found")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Profile Information")
        new_name = st.text_input("Full Name", value=user_data[2] or "")
        
        if st.button("💾 Update Profile"):
            conn = sqlite3.connect('hiresense.db')
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET name = ? WHERE email = ?", (new_name, st.session_state["user_email"]))
            conn.commit()
            conn.close()
            st.success("Profile updated!")
            st.rerun()
    
    with col2:
        st.subheader("📊 Account Statistics")
        st.info(f"**Email:** {user_data[0]}")
        st.info(f"**Member Since:** {user_data[3]}")
        st.info(f"**Last Login:** {user_data[4]}")

def show_history_page():
    """Display user's ranking history"""
    st.title("📈 Ranking History")
    
    conn = sqlite3.connect('hiresense.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resume_history WHERE user_email = ? ORDER BY created_at DESC", (st.session_state["user_email"],))
    history = cursor.fetchall()
    conn.close()
    
    if not history:
        st.info("No ranking history found. Start by analyzing some resumes!")
        return
    
    for record in history:
        with st.expander(f"📋 {record[2]} - {record[5]}"):
            st.text_area("Job Description", value=record[3], height=100, disabled=True)
            
            try:
                results_df = pd.read_json(record[4])
                st.dataframe(results_df[['Rank', 'Resume', 'Match Score', 'Predicted Category']], hide_index=True)
            except:
                st.warning("Could not load results data")

def show_dashboard():
    """Main authenticated dashboard with navigation"""
    # Sidebar navigation
    st.sidebar.title("🤖 HireSense AI")
    st.sidebar.markdown("---")
    
    page = st.sidebar.selectbox(
        "📍 Navigate",
        ["🏠 Dashboard", "🧠 Model Training", "👤 Profile", "📈 History"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(f"**Logged in as:** {st.session_state['user_email']}")
    
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state["user_email"] = None
        st.rerun()
    
    # Route to different pages
    if page == "🏠 Dashboard":
        show_main_dashboard()
    elif page == "🧠 Model Training":
        show_model_training()
    elif page == "👤 Profile":
        show_profile_page()
    elif page == "📈 History":
        show_history_page()

def main():
    """Main application entry point"""
    # Initialize database
    init_database()
    
    # Show appropriate page based on authentication
    if not st.session_state["authenticated"]:
        show_login_page()
    else:
        show_dashboard()

if __name__ == "__main__":
    main()
