# Codveda Technology — Data Analytics Internship

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-lightblue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

This repository contains all tasks completed during my **Data Analytics Internship at Codveda Technology**. The internship covers three levels of data analytics — from basic data cleaning all the way to advanced machine learning and natural language processing.

---

## 👤 Intern Information

- **Name:** Mukarama Uthman
- **Domain:** Data Analytics
- **Organization:** Codveda Technology
- **Duration:** 20/03/2026 – 20/04/2026

---

## 📁 Repository Structure

```
Codveda-Data-Analytics-Internship/
│
├── data/
│   ├── house.csv                  # Boston Housing Dataset
│   ├── iris.csv                   # Iris Flower Dataset
│   ├── churn-bigml-80.csv         # Churn Training Data
│   ├── churn-bigml-20.csv         # Churn Testing Data
│   └── sentiment.csv              # Social Media Sentiment Dataset
│
├── Level_1/
│   ├── task1_data_cleaning.py
│   └── task2_eda.py
│
├── Level_2/
│   ├── task3_regression.py
│   └── task4_kmeans_clustering.py
│
├── Level_3/
│   ├── task5_churn_classification.py
│   └── task6_sentiment_analysis.py
│
├── outputs/                       # All generated charts and plots
│
└── README.md
```

---

## 📊 Tasks Overview

### 🟢 Level 1 — Basic

#### Task 1: Data Cleaning and Preprocessing
**Dataset:** Boston Housing Dataset (`house.csv`)

**What was done:**
- Loaded the dataset using pandas and assigned correct column names
- Checked for and confirmed no missing values or duplicate rows
- Detected outliers using the IQR (Interquartile Range) method
- Corrected data types for categorical columns (CHAS, RAD)
- Saved the cleaned dataset for reuse in other tasks

**Tools:** Python, pandas, numpy, matplotlib

**Output:** Boxplot visualization of outliers across all features

---

#### Task 2: Exploratory Data Analysis (EDA)
**Dataset:** Boston Housing Dataset (`house.csv`)

**What was done:**
- Calculated summary statistics — mean, median, mode, standard deviation
- Visualized data distributions using histograms and boxplots
- Created scatter plots to examine relationships between features and house price
- Generated a correlation heatmap to identify strongly related features

**Key Findings:**
- `RM` (number of rooms) has the strongest **positive** correlation with house price (r = 0.70)
- `LSTAT` (% lower-status population) has the strongest **negative** correlation (r = -0.74)
- Average house price in the dataset is **$22,530**

**Tools:** Python, pandas, matplotlib, seaborn

**Outputs:** Histograms, boxplots, scatter plots, correlation heatmap

---

### 🟡 Level 2 — Intermediate

#### Task 1: Regression Analysis
**Dataset:** Boston Housing Dataset (`house.csv`)

**What was done:**
- Split the dataset into 80% training and 20% testing sets
- Applied StandardScaler to normalize all features
- Trained a Linear Regression model using scikit-learn
- Evaluated the model using R², MSE, RMSE, and MAE
- Visualized actual vs predicted prices, residuals, and feature coefficients

**Results:**
| Metric | Value |
|--------|-------|
| R² Score | 0.6522 |
| RMSE | $4,402 |
| MAE | $3,180 |

**Interpretation:** The model explains **65.2%** of the variation in house prices, with predictions accurate to within ~$4,400 on average.

**Tools:** Python, pandas, scikit-learn, matplotlib

**Outputs:** Actual vs predicted chart, residuals plot, feature coefficients chart, sample predictions chart

---

#### Task 3: Clustering Analysis (K-Means)
**Dataset:** Iris Flower Dataset (`iris.csv`)

**What was done:**
- Standardized all 4 numerical features using StandardScaler
- Used the **Elbow Method** to determine the optimal number of clusters (K=3)
- Applied K-Means clustering with K=3
- Visualized clusters on petal features, sepal features, and a PCA 2D projection
- Compared K-Means predicted clusters against actual species labels

**Key Finding:** K-Means **independently discovered** the 3 flower species (Setosa, Versicolor, Virginica) without ever being told what they were — demonstrating the power of unsupervised learning.

**Tools:** Python, scikit-learn, matplotlib, seaborn

**Outputs:** Elbow curve, petal clusters, sepal clusters, PCA visualization, actual vs predicted comparison

---

### 🔴 Level 3 — Advanced

#### Task 1: Predictive Modeling (Classification) — Churn Prediction
**Dataset:** Telecom Churn Dataset (`churn-bigml-80.csv`, `churn-bigml-20.csv`)

**What was done:**
- Preprocessed data — encoded categorical variables, scaled features
- Trained and evaluated 3 classification models: Logistic Regression, Decision Tree, Random Forest
- Evaluated using accuracy, precision, recall, and F1-score
- Performed hyperparameter tuning with GridSearchCV on the best model
- Identified the most important features driving customer churn

**Results:**
| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | 85.3% | 0.26 |
| Decision Tree | 91.8% | 0.72 |
| Random Forest | 94.6% | 0.78 |
| **Tuned Random Forest** | **95.5%** | **0.83** |

**Top churn predictors:** Total day minutes, Total day charge, Customer service calls

**Tools:** Python, scikit-learn, pandas, matplotlib, seaborn

**Outputs:** Model comparison chart, confusion matrices, feature importance chart, churn distribution pie chart

---

#### Task 3: Natural Language Processing — Sentiment Analysis
**Dataset:** Social Media Sentiment Dataset (`sentiment.csv`)

**What was done:**
- Preprocessed text data: lowercasing, URL removal, punctuation removal, tokenization, stopword removal, and lemmatization using NLTK
- Simplified 279 sentiment categories into 3 groups: Positive, Negative, Neutral
- Performed sentiment analysis using **TextBlob** — calculated polarity and subjectivity scores
- Visualized sentiment distribution, polarity histogram, platform breakdown, and word clouds

**Key Findings:**
- The dataset is overall **slightly positive** in tone
- Instagram had the highest volume of posts
- Word clouds revealed distinct vocabulary patterns across sentiment categories

**Tools:** Python, NLTK, TextBlob, WordCloud, pandas, matplotlib, seaborn

**Outputs:** Sentiment distribution chart, polarity histogram, polarity vs subjectivity scatter, platform breakdown chart, word clouds

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels nltk textblob wordcloud
```

### Running the Code
1. Clone this repository:
```bash
git clone https://github.com/YourUsername/Codveda-Data-Analytics-Internship.git
cd Codveda-Data-Analytics-Internship
```

2. Place the datasets in the `data/` folder

3. Run any task:
```bash
python Level_1/task1_data_cleaning.py
python Level_1/task2_eda.py
python Level_2/task3_regression.py
python Level_2/task4_kmeans_clustering.py
python Level_3/task5_churn_classification.py
python Level_3/task6_sentiment_analysis.py
```

---

## 📦 Libraries Used

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, manipulation, and analysis |
| `numpy` | Numerical computations |
| `matplotlib` | Data visualization and plotting |
| `seaborn` | Statistical data visualization |
| `scikit-learn` | Machine learning models and preprocessing |
| `nltk` | Natural language processing |
| `textblob` | Sentiment polarity analysis |
| `wordcloud` | Word frequency visualization |

---

## 📈 Key Learnings

- How to clean and preprocess real-world datasets
- Exploratory Data Analysis techniques to uncover patterns
- Building and evaluating regression and classification models
- Unsupervised learning with K-Means clustering
- Natural Language Processing and sentiment analysis
- Hyperparameter tuning to improve model performance

---

## 📬 Contact

- **LinkedIn:** [Mukarama Uthman](https://www.linkedin.com/in/mukarama-uthman-7b40182b5)
- **GitHub:** [mukaramauthman3-prog](https://github.com/mukaramauthman3-prog)
- **Email:** mukarama.uthman@ucc.edu.gh

---

*Completed as part of the Codveda Technology Data Analytics Internship Program*
*#CodvedaJourney #CodvedaExperience #FutureWithCodveda*
