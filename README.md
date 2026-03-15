# 📄 Resume / Candidate Screening System
### Future Interns — Machine Learning Task 3 (2026)

## 📌 Overview
An ML-powered resume screening system that automatically reads,
scores, and ranks candidates based on a given job role — reducing
recruiter workload and enabling faster, more objective hiring decisions.

## 🎯 Objective
- Extract skills from raw resume text using NLP
- Compare resumes against job descriptions
- Score and rank candidates by role fit
- Identify skill gaps for each candidate

## 🛠️ Tech Stack
- **Language:** Python
- **NLP:** NLTK · spaCy (tokenization, lemmatization, skill extraction)
- **Features:** TF-IDF Vectorization + Cosine Similarity
- **Libraries:** Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn

## 📁 Project Structure
```
FUTURE_ML_03/
├── data/
│   └── Resume.csv                  # Kaggle resume dataset
├── outputs/
│   ├── candidate_ranking.png
│   ├── similarity_vs_skill_match.png
│   ├── skill_gap_analysis.png
│   └── score_distribution.png
├── resume_screening_system.py
└── README.md
```

## ⚙️ How to Run
```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

# Install dependencies
pip install nltk scikit-learn pandas numpy matplotlib seaborn spacy
python -m spacy download en_core_web_sm

# Run the system
python resume_screening_system.py
```

## 🔄 ML Pipeline
1. Load resume dataset (`Resume.csv`)
2. Clean text → lowercase, remove noise, lemmatize
3. Extract skills using a 50+ skill bank with regex matching
4. Build TF-IDF matrix for all resumes + job description
5. Compute Cosine Similarity score per resume
6. Calculate Skill Match percentage vs job requirements
7. Final Score = **60% Cosine Similarity + 40% Skill Match**
8. Rank candidates and identify skill gaps

## 📊 Scoring Formula
| Component | Weight | Description |
|-----------|--------|-------------|
| TF-IDF Cosine Similarity | 60% | Overall resume-JD text match |
| Skill Match % | 40% | Matched skills vs required skills |

## 🎯 Supported Job Roles
| Role | Key Skills Required |
|------|-------------------|
| Data Scientist | Python, ML, TensorFlow, NLP, SQL, Statistics |
| Software Engineer | Java, JavaScript, REST API, Docker, Git |
| ML Engineer | PyTorch, Keras, MLOps, Docker, AWS |
| Data Analyst | SQL, Excel, Tableau, Power BI, Statistics |

## 📈 Output Charts
- **candidate_ranking.png** — Top candidates ranked per job role
- **similarity_vs_skill_match.png** — Scatter plot of all candidates
- **skill_gap_analysis.png** — Skill gap pie chart per role
- **score_distribution.png** — Score distribution histogram

## 🔍 Verdict Thresholds
| Score | Verdict |
|-------|---------|
| ≥ 60% | ✅ Shortlisted |
| 35–60% | 🟡 Review |
| < 35% | ❌ Not Shortlisted |

## 💡 Business Impact
- ✔ Screens hundreds of resumes in seconds
- ✔ Ranks candidates objectively by job fit
- ✔ Highlights skill gaps for actionable feedback
- ✔ Supports multiple job roles simultaneously
- ✔ Reduces recruiter workload drastically

## 📂 Dataset
**Resume Dataset — Kaggle**
🔗 https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

## 👤 Author
**Tanam Adithya**
[GitHub](https://github.com/Adithya-76) · [LinkedIn](https://linkedin.com/in/adithya-tanam-al76)