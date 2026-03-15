# ============================================================
#  Resume / Candidate Screening & Ranking System
#  Future Interns — Machine Learning Task 3 (2026)
#  Author: Tanam Adithya
# ============================================================
#
#  Dataset: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
#  Place 'Resume.csv' inside the data/ folder.
#  If not found, synthetic resumes are auto-generated.
#
#  Install dependencies:
#  pip install nltk scikit-learn pandas numpy matplotlib seaborn spacy pypdf2
#  python -m spacy download en_core_web_sm
# ============================================================

import os
import re
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
import spacy

warnings.filterwarnings('ignore')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK downloads ────────────────────────────────────────────
for pkg in ['stopwords', 'wordnet', 'punkt', 'punkt_tab']:
    nltk.download(pkg, quiet=True)

# ── spaCy model ───────────────────────────────────────────────
try:
    nlp = spacy.load('en_core_web_sm')
    print("✅ spaCy model loaded.")
except OSError:
    print("⚠️  spaCy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None

# =============================================================
# 1. SKILL BANK
# =============================================================

SKILL_BANK = [
    'python', 'java', 'javascript', 'c++', 'c#', 'r', 'sql', 'php', 'swift',
    'kotlin', 'go', 'rust', 'scala', 'typescript', 'bash', 'matlab',
    'machine learning', 'deep learning', 'nlp', 'computer vision',
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'opencv',
    'natural language processing', 'neural network', 'reinforcement learning',
    'transformers', 'bert', 'llm',
    'data analysis', 'data science', 'data visualization', 'pandas', 'numpy',
    'matplotlib', 'seaborn', 'plotly', 'tableau', 'power bi', 'excel',
    'statistics', 'hypothesis testing', 'regression', 'classification',
    'html', 'css', 'react', 'node.js', 'flask', 'django', 'fastapi',
    'rest api', 'graphql', 'bootstrap',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'git', 'github',
    'ci/cd', 'linux', 'devops', 'mlops',
    'mysql', 'postgresql', 'mongodb', 'redis', 'firebase', 'sqlite',
    'communication', 'teamwork', 'leadership', 'problem solving',
    'project management', 'agile', 'scrum',
]

# =============================================================
# 2. JOB DESCRIPTIONS
# =============================================================

JOB_DESCRIPTIONS = {
    'Data Scientist': """
        Looking for a Data Scientist with strong skills in Python, machine learning,
        deep learning, TensorFlow, PyTorch, NLP, data analysis, statistics,
        SQL, pandas, numpy, matplotlib, scikit-learn, data visualization,
        hypothesis testing, regression, classification, and Git.
        Experience with AWS or GCP is a plus.
    """,
    'Software Engineer': """
        Seeking a Software Engineer proficient in Python, Java, JavaScript,
        REST API, Git, GitHub, Docker, SQL, MySQL, HTML, CSS, React,
        Node.js, agile, problem solving, communication, and Linux.
        Experience with CI/CD and cloud platforms preferred.
    """,
    'ML Engineer': """
        Looking for an ML Engineer skilled in Python, machine learning,
        deep learning, TensorFlow, PyTorch, Keras, scikit-learn, MLOps,
        Docker, Kubernetes, AWS, SQL, Git, data pipelines, NLP,
        computer vision, and model deployment.
    """,
    'Data Analyst': """
        Hiring a Data Analyst with expertise in SQL, Python, Excel,
        data visualization, Tableau, Power BI, pandas, numpy,
        statistics, hypothesis testing, matplotlib, seaborn,
        communication, and problem solving.
    """,
}

# =============================================================
# 3. RESUME FILE READER
# =============================================================

def read_resume_file(file_path: str) -> str:
    """
    Read resume from a file path.
    Supports: .txt, .pdf
    """
    file_path = file_path.strip().strip('"').strip("'")  # Clean pasted path

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return ""

    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.txt':
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        print(f"✅ TXT resume loaded: {os.path.basename(file_path)}")
        return text

    elif ext == '.pdf':
        try:
            import PyPDF2
            text = ""
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() or ""
            print(f"✅ PDF resume loaded: {os.path.basename(file_path)}")
            return text
        except ImportError:
            print("❌ PyPDF2 not installed. Run: pip install pypdf2")
            return ""
        except Exception as e:
            print(f"❌ Error reading PDF: {e}")
            return ""

    else:
        print(f"❌ Unsupported file type '{ext}'. Use .txt or .pdf")
        return ""

# =============================================================
# 4. LOAD DATASET
# =============================================================

KAGGLE_FILE = 'data/Resume.csv'

if os.path.exists(KAGGLE_FILE):
    df_raw = pd.read_csv(KAGGLE_FILE)
    print(f"✅ Kaggle dataset loaded: {df_raw.shape[0]} resumes")
    if 'Resume_str' in df_raw.columns:
        df = df_raw[['Resume_str', 'Category']].copy()
        df.columns = ['resume_text', 'job_category']
    else:
        text_col = df_raw.select_dtypes(include='object').columns[0]
        df = df_raw[[text_col]].copy()
        df.columns = ['resume_text']
        df['job_category'] = 'General'
    df = df.dropna(subset=['resume_text'])
    df = df.sample(min(100, len(df)), random_state=42).reset_index(drop=True)
else:
    print("⚠️  Kaggle CSV not found. Generating synthetic resumes...")
    random.seed(42)
    synthetic_resumes = {
        'Data Scientist': [
            "Experienced Data Scientist with 3 years in Python, machine learning, TensorFlow, deep learning, NLP. Built classification and regression models. Skilled in pandas, numpy, matplotlib, SQL, scikit-learn, and Git. Experience with AWS and data visualization using Tableau.",
            "Data Scientist proficient in Python, PyTorch, statistics, hypothesis testing, data analysis. Developed NLP pipelines using BERT and transformers. Strong in scikit-learn, pandas, seaborn, and GitHub.",
        ],
        'Software Engineer': [
            "Software Engineer with 4 years experience in Java, Python, JavaScript, REST API, Docker, Git, MySQL. Built scalable web applications using React and Node.js. Experienced in CI/CD and Linux environments.",
            "Full Stack Software Engineer skilled in Python, JavaScript, HTML, CSS, React, Flask, SQL, GitHub. Strong problem solving, communication, and agile teamwork skills.",
        ],
        'ML Engineer': [
            "ML Engineer with expertise in Python, TensorFlow, PyTorch, Keras, scikit-learn, MLOps, Docker, Kubernetes, AWS. Deployed production ML models with CI/CD pipelines. Skilled in NLP and computer vision.",
            "Machine Learning Engineer proficient in Python, deep learning, model deployment, Docker, AWS, SQL, Git, data pipelines, and NLP.",
        ],
        'Data Analyst': [
            "Data Analyst with 2 years experience in SQL, Python, Excel, Tableau, Power BI, data visualization, statistics. Built interactive dashboards for business reporting.",
            "Business Data Analyst skilled in SQL, Excel, Python, pandas, matplotlib, hypothesis testing, and seaborn.",
        ],
    }
    rows = []
    for category, resumes in synthetic_resumes.items():
        for _ in range(25):
            rows.append({'resume_text': random.choice(resumes), 'job_category': category})
    df = pd.DataFrame(rows)
    print(f"✅ Synthetic dataset created: {len(df)} resumes")

# =============================================================
# 5. TEXT PREPROCESSING
# =============================================================

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

df['clean_resume'] = df['resume_text'].apply(clean_text)
print("✅ Text preprocessing complete.")

# =============================================================
# 6. SKILL EXTRACTION
# =============================================================

def extract_skills(text: str) -> list:
    text_lower = text.lower()
    return [skill for skill in SKILL_BANK
            if re.search(r'\b' + re.escape(skill) + r'\b', text_lower)]

df['extracted_skills'] = df['resume_text'].apply(extract_skills)
df['skill_count']      = df['extracted_skills'].apply(len)

# =============================================================
# 7. SCREENING FUNCTION
# =============================================================

def screen_candidates(job_role: str, top_n: int = 10) -> pd.DataFrame:
    if job_role not in JOB_DESCRIPTIONS:
        print(f"❌ Job role not found. Available: {list(JOB_DESCRIPTIONS.keys())}")
        return pd.DataFrame()

    jd_text   = JOB_DESCRIPTIONS[job_role]
    jd_clean  = clean_text(jd_text)
    jd_skills = extract_skills(jd_text)

    corpus = [jd_clean] + df['clean_resume'].tolist()
    tfidf  = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    matrix = tfidf.fit_transform(corpus)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    results = df.copy()
    results['similarity_pct'] = (scores * 100).round(2)

    def skill_match(candidate_skills):
        matched   = [s for s in jd_skills if s in candidate_skills]
        missing   = [s for s in jd_skills if s not in candidate_skills]
        match_pct = (len(matched) / len(jd_skills) * 100) if jd_skills else 0
        return matched, missing, round(match_pct, 1)

    results[['matched_skills', 'missing_skills', 'skill_match_pct']] = \
        results['extracted_skills'].apply(lambda s: pd.Series(skill_match(s)))

    results['final_score'] = (
        0.6 * results['similarity_pct'] + 0.4 * results['skill_match_pct']
    ).round(2)

    results = results.sort_values('final_score', ascending=False).head(top_n)
    results['rank']     = range(1, len(results) + 1)
    results['job_role'] = job_role

    return results[['rank', 'job_category', 'job_role', 'similarity_pct',
                     'skill_match_pct', 'final_score',
                     'matched_skills', 'missing_skills', 'skill_count']]

# =============================================================
# 8. SCREEN A SINGLE RESUME
# =============================================================

def screen_single_resume(resume_text: str, job_role: str):
    if job_role not in JOB_DESCRIPTIONS:
        print(f"❌ Job role not found. Available: {list(JOB_DESCRIPTIONS.keys())}")
        return

    jd_text   = JOB_DESCRIPTIONS[job_role]
    jd_clean  = clean_text(jd_text)
    jd_skills = extract_skills(jd_text)

    res_clean  = clean_text(resume_text)
    res_skills = extract_skills(resume_text)

    tfidf  = TfidfVectorizer(ngram_range=(1, 2))
    matrix = tfidf.fit_transform([jd_clean, res_clean])
    sim    = cosine_similarity(matrix[0:1], matrix[1:]).flatten()[0] * 100

    matched   = [s for s in jd_skills if s in res_skills]
    missing   = [s for s in jd_skills if s not in res_skills]
    skill_pct = (len(matched) / len(jd_skills) * 100) if jd_skills else 0
    final     = round(0.6 * sim + 0.4 * skill_pct, 2)

    if final >= 60:
        verdict = "✅ SHORTLISTED"
    elif final >= 35:
        verdict = "🟡 REVIEW"
    else:
        verdict = "❌ NOT SHORTLISTED"

    print(f"\n{'='*60}")
    print(f"  RESUME SCREENING REPORT")
    print(f"{'='*60}")
    print(f"  Job Role         : {job_role}")
    print(f"  Similarity Score : {sim:.1f}%")
    print(f"  Skill Match      : {skill_pct:.1f}%  ({len(matched)}/{len(jd_skills)} skills)")
    print(f"  Final Score      : {final}%")
    print(f"  Verdict          : {verdict}")
    print(f"\n  ✅ Matched Skills : {', '.join(matched) or 'None'}")
    print(f"  ❌ Missing Skills : {', '.join(missing) or 'None'}")
    print(f"{'='*60}")

# =============================================================
# 9. BULK SCREENING + CHARTS
# =============================================================

print(f"\n{'='*65}")
print("  BULK CANDIDATE SCREENING")
print(f"{'='*65}")

all_results = {}
for role in JOB_DESCRIPTIONS.keys():
    results = screen_candidates(role, top_n=5)
    all_results[role] = results
    print(f"\n🎯 {role}")
    for _, row in results.iterrows():
        print(f"  #{int(row['rank'])} | Score: {row['final_score']:.1f}% "
              f"| Matched: {len(row['matched_skills'])} skills "
              f"| Missing: {len(row['missing_skills'])} skills")

os.makedirs('outputs', exist_ok=True)
colors = ['#4F86C6', '#F4A261', '#2A9D8F', '#E76F51']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for idx, (role, results) in enumerate(all_results.items()):
    ax     = axes[idx]
    labels = [f"#{int(r['rank'])} ({r['job_category'][:10]})" for _, r in results.iterrows()]
    scores = results['final_score'].tolist()
    bars   = ax.barh(labels[::-1], scores[::-1], color=colors[idx], edgecolor='white')
    ax.set_title(f'Top Candidates — {role}', fontweight='bold', fontsize=11)
    ax.set_xlabel('Final Score (%)')
    ax.set_xlim(0, 100)
    for bar, score in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{score:.1f}%', va='center', fontsize=9)
plt.suptitle('Candidate Ranking by Job Role', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/candidate_ranking.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Charts saved to outputs/")

# =============================================================
# 10. INTERACTIVE RESUME TESTER
# =============================================================

print(f"\n{'='*65}")
print("  RESUME TESTER — Test Your Own Resume")
print(f"{'='*65}")
print("  Supported formats : .txt  |  .pdf")
print("  Tip               : Right-click your file → Copy as path")
print("                      then paste it here directly.\n")

file_path = input("  📂 Paste resume file path (or press Enter to skip): ").strip()

if file_path:
    resume_text = read_resume_file(file_path)
else:
    print("  ℹ️  Skipped. Using built-in sample resume.")
    resume_text = """
        Final year Computer Science student specializing in AI and Machine Learning.
        Proficient in Python, TensorFlow, PyTorch, scikit-learn, and NLP.
        Built projects in deep learning, data analysis, pandas, numpy, matplotlib.
        Familiar with SQL, Git, GitHub, and AWS. Strong problem solving skills.
        Experience with classification, regression, and data visualization.
    """

if resume_text:
    print(f"\n  Available job roles:")
    for i, role in enumerate(JOB_DESCRIPTIONS.keys(), 1):
        print(f"    {i}. {role}")

    role_input = input("\n  🎯 Enter number or role name: ").strip()

    role_list = list(JOB_DESCRIPTIONS.keys())
    if role_input.isdigit() and 1 <= int(role_input) <= len(role_list):
        selected_role = role_list[int(role_input) - 1]
    elif role_input in JOB_DESCRIPTIONS:
        selected_role = role_input
    else:
        print("  ⚠️  Not recognized. Defaulting to 'Data Scientist'.")
        selected_role = 'Data Scientist'

    screen_single_resume(resume_text, selected_role)

# =============================================================
# 11. FINAL SUMMARY
# =============================================================

print(f"\n{'='*65}")
print("  FINAL SUMMARY")
print(f"{'='*65}")
print(f"  Total resumes screened : {len(df)}")
print(f"  Job roles supported    : {len(JOB_DESCRIPTIONS)}")
print(f"  Skills in skill bank   : {len(SKILL_BANK)}")
print(f"  Scoring formula        : 60% TF-IDF Cosine + 40% Skill Match")
print(f"  Output charts          : saved to outputs/")
print(f"{'='*65}")