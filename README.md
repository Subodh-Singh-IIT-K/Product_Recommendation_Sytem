# Sentiment-Based Product Recommendation System 🛍️🤖

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB1600.svg?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP-green.svg)](https://www.nltk.org/)
[![Imbalanced-Learn](https://img.shields.io/badge/SMOTE-imblearn-yellow.svg)](https://imbalanced-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-brightgreen.svg)]()

An end-to-end **Hybrid Machine Learning & Natural Language Processing (NLP)** system that solves product recommendation challenges for e-commerce platforms by combining **Collaborative Filtering** with **Sentiment Analysis**.

---

## 📌 Table of Contents

- [Executive Summary](#-executive-summary)
- [Problem Statement](#-problem-statement)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset Overview](#-dataset-overview)
- [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Text Preprocessing & Feature Engineering](#-text-preprocessing--feature-engineering)
- [Sentiment Classification Models](#-sentiment-classification-models)
- [Recommendation Engine (Collaborative Filtering)](#-recommendation-engine-collaborative-filtering)
- [Hybrid 2-Stage Recommendation Pipeline](#-hybrid-2-stage-recommendation-pipeline)
- [Sample Recommendation Output](#-sample-recommendation-output)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Quickstart Guide](#-installation--quickstart-guide)
- [Technologies & Libraries](#-technologies--libraries)
- [Future Enhancements](#-future-enhancements)
- [Author & License](#-author--license)

---

## 🌟 Executive Summary

Traditional recommendation systems rely solely on user ratings (1 to 5 stars). However, star ratings often suffer from user bias, rating inflation, or superficial feedback. A product may have high star ratings but contain critical complaints in the textual reviews.

This project implements a **2-stage hybrid recommendation pipeline**:
1. **Candidate Generation**: Recommends the **Top 20 products** for a given user using **User-Based Collaborative Filtering** (Adjusted Cosine Similarity).
2. **Sentiment Reranking**: Analyzes real user textual reviews for these 20 products using a fine-tuned **NLP Sentiment Classifier**, calculates the percentage of positive sentiment, and outputs the **Top 5 highest-rated and positively received products**.

---

## 🎯 Problem Statement

E-commerce platforms like Amazon, Flipkart, and Walmart face two primary challenges:
1. **Information Overload**: Users struggle to find products tailored to their taste among thousands of options.
2. **Misleading Ratings**: High numerical ratings often hide critical product flaws expressed in text reviews.

**Objective**: Build a robust, scalable system that:
- Accurately classifies review sentiment as **Positive** or **Negative**.
- Implements both **User-User** and **Item-Item Collaborative Filtering** and selects the best performer via RMSE.
- Integrates sentiment scores to recommend the **Top 5 most reliable products** to any registered user.

---

## 🚀 Key Features

- **Comprehensive Data Cleaning & Imputation**: Handles high-cardinality nulls, cleans non-informative attributes, and merges titles with review text.
- **Advanced NLP Pipeline**: Custom tokenization, punctuation removal, stopword filtering, POS tagging, and lemmatization using `NLTK` and `spaCy`.
- **Handling Severe Class Imbalance**: Addresses the 89:11 positive-to-negative sentiment skew using **SMOTE** (Synthetic Minority Over-sampling Technique).
- **Multi-Model Sentiment Benchmarking**: Evaluates and hyperparameter-tunes **Logistic Regression**, **Random Forest**, and **XGBoost**.
- **Adjusted Cosine Collaborative Filtering**: Accounts for user rating scale differences (optimistic vs. critical raters) around user mean ratings.
- **Sentiment-Driven Reranking**: Filters candidates based on predicted positive sentiment percentage ratio.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Raw Dataset: sample30.csv] --> B[Data Cleaning & Preprocessing]
    
    %% Branch 1: Sentiment Analysis Pipeline
    B --> C1[Text Cleaning & Lemmatization]
    C1 --> C2[TF-IDF Feature Extraction]
    C2 --> C3[Handle Class Imbalance with SMOTE]
    C3 --> C4[Train & Tune Sentiment Classifiers]
    C4 --> C5[Best Sentiment Model: Logistic Regression]

    %% Branch 2: Recommender Engine Pipeline
    B --> D1[User-Item Rating Matrix]
    D1 --> D2[Adjusted Cosine Similarity Engine]
    D2 --> D3[User-User vs Item-Item RMSE Evaluation]
    D3 --> D4[Selected Model: User-User Collaborative Filtering]

    %% Hybrid Integration
    U([User Input: username]) --> D4
    D4 --> E1[Generate Top 20 Product Candidates]
    E1 --> E2[Extract Product Reviews]
    C5 --> E3[Predict Sentiment on Product Reviews]
    E2 --> E3
    E3 --> E4[Compute % Positive Sentiment per Product]
    E4 --> F([Output: Top 5 Recommended Products])
```

---

## 📊 Dataset Overview

The dataset (`sample30.csv`) contains **30,000 product reviews** across multiple e-commerce categories with 15 attributes:

| Column Name | Description | Data Type |
| :--- | :--- | :--- |
| `id` | Unique Product ID | String |
| `name` | Name / Title of the Product | String |
| `brand` | Product Brand (e.g., Clorox, Sony, etc.) | String |
| `categories` | Product Category hierarchy | String |
| `reviews_rating` | User rating on a scale of 1 to 5 | Float / Integer |
| `reviews_text` | Detailed written review by the user | Text |
| `reviews_title` | Short summary title of the review | Text |
| `reviews_username` | Unique username of the reviewer | String |
| `user_sentiment` | Target variable: `Positive` or `Negative` | Categorical |

---

## 🔍 Exploratory Data Analysis (EDA)

Key discoveries from data exploration:
- **Rating Distribution Skew**: Over 70% of reviews are 5-star ratings, indicating a strong positive bias in numerical ratings.
- **Class Imbalance**: ~89% of user reviews are labeled **Positive**, while only ~11% are **Negative**.
- **Rating vs. Sentiment Divergence**: There are over 2,300 records where users provided high star ratings (4 or 5 stars) but expressed negative sentiment in their written review text.
- **Brand Dominance**: Brands like `Clorox` accounted for the highest volume of total reviews (both positive and negative).

---

## 🧹 Text Preprocessing & Feature Engineering

1. **Text Combination**: Merged `reviews_title` and `reviews_text` into `reviews_combined` for complete context.
2. **Cleaning & Normalization**:
   - Lowercased all text.
   - Removed URLs, HTML tags, punctuation, special characters, and digits via regex.
3. **Stopwords & Lemmatization**:
   - Filtered standard NLTK English stopwords.
   - Applied `WordNetLemmatizer` with Part-of-Speech (POS) tags to reduce words to their dictionary lemma.
4. **TF-IDF Vectorization**:
   - Converted cleaned text to numerical vectors using `TfidfVectorizer(max_features=5000, max_df=0.95, min_df=2, ngram_range=(1,2))`.
5. **Class Imbalance Handling**:
   - Applied **SMOTE** on TF-IDF features to achieve a balanced 50:50 representation across positive and negative sentiments.

---

## 🤖 Sentiment Classification Models

Six configurations across three algorithms were trained and evaluated using stratified test splits:

| Model | Accuracy | Sensitivity (Recall) | Specificity | Precision | F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Logistic Regression (Base)** | **0.87** | **0.89** | **0.74** | **0.97** | **0.93** | **Selected Best** |
| 🔹 Logistic Regression (Tuned) | 0.88 | 0.92 | 0.58 | 0.95 | 0.93 | Evaluated |
| 🔹 Random Forest (Base) | 0.91 | 0.97 | 0.42 | 0.93 | 0.95 | Evaluated |
| 🔹 Random Forest (Tuned) | 0.83 | 0.86 | 0.60 | 0.95 | 0.90 | Evaluated |
| 🔹 XGBoost (Base) | 0.89 | 0.93 | 0.60 | 0.95 | 0.94 | Evaluated |
| 🔹 XGBoost (Tuned) | 0.89 | 0.92 | 0.58 | 0.95 | 0.93 | Evaluated |

### 💡 Why Logistic Regression (Base Model) was Chosen:
Although Random Forest achieved higher raw accuracy, its **Specificity (0.42)** was critically low (failing to identify negative reviews). The **Base Logistic Regression model** delivered the best balance of:
- High **Precision (0.97)** and **F1-Score (0.93)**.
- Superior **Specificity (0.74)**, ensuring reliable identification of negative reviews.

---

## 🤝 Recommendation Engine (Collaborative Filtering)

Both User-Based and Item-Based Collaborative Filtering models were constructed using normalized user-item rating matrices:

### 1. User-Based Collaborative Filtering (User-User)
- Computes **Adjusted Cosine Similarity** across users by mean-centering user ratings to account for rating tendencies.
- Predicts unrated product scores as a weighted average of similar users' ratings.

### 2. Item-Based Collaborative Filtering (Item-Item)
- Computes pairwise cosine similarity between product vectors.

### Model Selection via Root Mean Square Error (RMSE):

| Recommendation Technique | RMSE Score (1-5 Scale) | Result |
| :--- | :---: | :---: |
| 🥇 **User-User Collaborative Filtering** | **2.55** | **Selected Winner** |
| 🥈 Item-Item Collaborative Filtering | **3.54** | Higher Error |

---

## ⚡ Hybrid 2-Stage Recommendation Pipeline

```
┌────────────────────────────────────────────────────────┐
│ 1. User requests recommendations: user_name            │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ 2. User-User Recommender generates TOP 20 products     │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Fetch all reviews for these 20 products             │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ 4. TF-IDF + Logistic Regression classifies sentiments  │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ 5. Calculate Positive Sentiment % for each product:   │
│    % Pos = (Positive Reviews / Total Reviews) * 100    │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ 6. Output TOP 5 Products with highest positive %       │
└────────────────────────────────────────────────────────┘
```

---

## 📈 Sample Recommendation Output

Example recommendation output for user: `charlie`

```python
# Function Call:
product_recommendations_user('charlie')
```

| Rank | Product Name | Positive Sentiment Count | Total Review Count | Positive Sentiment % |
| :---: | :--- | :---: | :---: | :---: |
| 🥇 **1** | **Red (special Edition) (dvdvideo)** | 623 | 672 | **92.71%** |
| 🥈 **2** | **Stargate (ws) (ultimate Edition) (director's Cut) (dvdvideo)** | 171 | 186 | **91.94%** |
| 🥉 **3** | **My Big Fat Greek Wedding 2 (blu-Ray + Dvd + Digital)** | 614 | 668 | **91.92%** |
| 🎖️ **4** | **100:Complete First Season (blu-Ray)** | 127 | 139 | **91.37%** |
| 🎖️ **5** | **Clorox Disinfecting Bathroom Cleaner** | 1,817 | 2,039 | **89.11%** |

---

## 📁 Project Directory Structure

```plaintext
product_recommendation_using_sentiment_analysis/
│
├── Product Recommendation System Using Sentiment Analysis.ipynb   # Complete End-to-End Jupyter Notebook
├── sample30.csv.zip                                                # Dataset archive (reviews & metadata)
├── requirements.txt                                                # Project dependencies
└── README.md                                                       # Project documentation
```

---

## 💻 Installation & Quickstart Guide

### 1. Prerequisites
- Python `3.8` or higher
- Jupyter Notebook or JupyterLab / Google Colab

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/product_recommendation_using_sentiment_analysis.git
cd product_recommendation_using_sentiment_analysis
```

### 3. Create and Activate a Virtual Environment
```bash
# On Windows (PowerShell)
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Download NLTK and spaCy Language Data
```bash
python -m nltk.downloader punkt averaged_perceptron_tagger wordnet stopwords
python -m spacy download en_core_web_sm
```

### 6. Extract the Dataset
Unzip `sample30.csv.zip` into the project directory:
```bash
# On Windows PowerShell
Expand-Archive -Path sample30.csv.zip -DestinationPath .

# On Linux/macOS
unzip sample30.csv.zip
```

### 7. Run the Jupyter Notebook
```bash
jupyter notebook "Product Recommendation System Using Sentiment Analysis.ipynb"
```

---

## 🛠️ Technologies & Libraries

- **Language**: Python 3.8+
- **Data Manipulation**: `pandas`, `numpy`
- **Natural Language Processing (NLP)**: `nltk`, `spacy`, `textblob`, `wordcloud`
- **Machine Learning**: `scikit-learn`, `xgboost`, `imbalanced-learn` (SMOTE)
- **Data Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Model Persistence**: `pickle`
- **Interactive Computing**: `Jupyter Notebook`

---

## 🔮 Future Enhancements

- [ ] **Transformer Models**: Experiment with fine-tuned RoBERTa / BERT / DeBERTa for advanced context and sarcasm detection in reviews.
- [ ] **Matrix Factorization**: Integrate Singular Value Decomposition (SVD) or LightFM to alleviate sparsity in collaborative filtering.
- [ ] **Web Deployment**: Deploy as a real-time interactive web app using **Streamlit** or **FastAPI + React**.
- [ ] **Real-Time Cold Start Handling**: Implement content-based fallback for new users with zero interaction history.

---

## 📄 Author & License

- **Author**: Subodh Singh
- **Repository**: [product_recommendation_using_sentiment_analysis](https://github.com/your-username/product_recommendation_using_sentiment_analysis)
- **License**: Distributed under the **MIT License**. See `LICENSE` for more information.

---

<p align="center">
  ⭐ If you found this project helpful, please consider giving it a star on GitHub! ⭐
</p>
