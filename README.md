#Automated Resume Screening System

An intelligent resume screening application that uses machine learning to rank resumes based on job descriptions.

## 🚀 Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the application:**
```bash
streamlit run app.py
```

3. **Access the app:**
- Open your browser to `http://localhost:8501`
- Register a new account or login
- Train the model with your CSV data
- Upload resumes and job descriptions for analysis

## 📋 Features

- **AI-Powered Ranking**: Uses TF-IDF and Random Forest for intelligent matching
- **PDF Processing**: Extracts text from uploaded resume files
- **Category Prediction**: Predicts resume categories using trained model
- **Interactive Dashboard**: Beautiful visualizations and charts
- **Export Results**: Download rankings as CSV or text reports
- **User Management**: Secure authentication and profile management
- **History Tracking**: Save and view past analysis results

## 🛠️ Technologies

- **Streamlit**: Web framework
- **scikit-learn**: Machine learning
- **pandas**: Data manipulation
- **pypdf**: PDF processing
- **SQLite**: Database
- **Plotly**: Visualizations

## 📊 Dataset

The application uses your `UpdatedResumeDataSet.csv` file for training the AI model.

## 🔧 Usage

1. **Model Training**: First, train the model using your CSV dataset
2. **Resume Analysis**: Upload PDF resumes and job descriptions
3. **View Results**: Get ranked results with match scores and category predictions
4. **Export Data**: Download results for further analysis

## 📁 Project Structure

```
├── app.py                    # Main application
├── requirements.txt          # Dependencies
├── UpdatedResumeDataSet.csv  # Training data
└── README.md                # This file
```

## 🎯 Key Features

- **Smart Matching**: AI-powered resume-job matching
- **Category Classification**: Automatic resume categorization
- **Visual Analytics**: Interactive charts and graphs
- **Secure Access**: User authentication and data protection
- **Export Options**: Multiple download formats
