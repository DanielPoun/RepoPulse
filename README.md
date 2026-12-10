
# RepoPulse — GitHub Repository Abandonment Predictor

A machine learning-powered repository analysis platform that
classifies GitHub repositories as active or abandoned based
on repository activity and engagement metrics.

## Overview

Open-source repositories can become inactive over time,
making it difficult for developers to identify actively
maintained projects.

RepoPulse analyzes repository activity using a Random Forest
classification model and provides an interactive Streamlit
dashboard for repository health assessment.

## Features

- GitHub repository search using live GitHub API
- Search repositories from the existing dataset
- Manual repository assessment
- Active and abandoned repository classification
- Model-generated classification probabilities
- Repository activity and engagement metrics
- Interactive dataset exploration
- Programming language distribution
- Optional GitHub personal access token support
- Custom Streamlit user interface

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| Random Forest | Classification algorithm |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Streamlit | Interactive web application |
| Requests | GitHub API integration |
| Joblib | Model serialization |
| Jupyter Notebook | Data analysis and model training |

## Dataset

The dataset contains 2,040 GitHub repositories.

### Input Features

| Feature | Description |
|---------|-------------|
| stars | Number of repository stars |
| forks | Number of repository forks |
| days_since_last_push | Days since the most recent push |
| repo_age_days | Repository age in days |
| open_issues | Number of open issues |

### Target Variable

- 0 — Active
- 1 — Abandoned

A repository is labelled as abandoned if it is archived
or has not received a push for more than 365 days.

## Machine Learning Workflow

1. Dataset loading
2. Target variable creation
3. Exploratory data analysis
4. Feature selection
5. Train-test split
6. Random Forest model training
7. Model evaluation
8. Model serialization
9. Streamlit application integration

## Model Configuration

- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Maximum depth: 10
- Random state: 42
- Training split: 80%
- Testing split: 20%

## Model Performance

| Metric | Result |
|--------|--------|
| Total samples | 2,040 |
| Training samples | 1,632 |
| Testing samples | 408 |
| Test accuracy | 99.02% |
| Weighted precision | 0.99 |
| Weighted recall | 0.99 |
| Weighted F1-score | 0.99 |

### Confusion Matrix

| Actual / Predicted | Active | Abandoned |
|--------------------|--------|-----------|
| Active | 270 | 0 |
| Abandoned | 4 | 134 |

### Feature Importance

| Feature | Importance |
|---------|------------|
| Days since last push | 84.95% |
| Repository age | 7.07% |
| Stars | 3.54% |
| Forks | 2.24% |
| Open issues | 2.21% |

## Exploratory Data Analysis

The analysis compares repository activity, abandonment
status and popularity.

- Average days since last push (active): 59 days
- Average days since last push (abandoned): 888 days

![Exploratory Data Analysis](images/eda_quick.png)

## Application Workflow

Repository Search / Manual Input
        ↓
Repository Feature Extraction
        ↓
Random Forest Classification
        ↓
Classification and Probability Scores
        ↓
Interactive Streamlit Dashboard

## Project Structure

```text
Github_Abandonment/
├── Dataset/
│   ├── github_processed.csv
│   └── github_trending_ai_repos_2026.csv
├── images/
│   └── eda_quick.png
├── data_exploration.ipynb
├── train_model.ipynb
├── testing.ipynb
├── testing2.ipynb
├── github_abandonment_model.pkl
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd Github_Abandonment
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run streamlit_app.py
```

### 4. Open the application

Open the following address in your browser:

http://localhost:8501

## GitHub API Authentication

A GitHub personal access token is optional.

Users can enter their own token through the application
sidebar to increase GitHub API rate limits.

No personal access token is required for dataset-based
or manual repository assessment.

## Model Limitations

The abandonment label is partly derived from days since
the last push, which is also an input feature.

This introduces target leakage and contributes to the
high classification accuracy.

The current model is intended as a repository activity
classification prototype rather than a validated forecast
of future repository abandonment.

## Future Enhancements

- Historical repository activity analysis
- Commit frequency and contributor activity tracking
- Time-based abandonment forecasting
- Additional repository maintenance indicators
- Model comparison and hyperparameter tuning
- Time-based model validation
- Automated dataset updates
- Cloud deployment

## Author

Daniel Athisaya Poun A C
