# Email Spam Detection with Machine Learning

Binary NLP classifier that distinguishes spam messages from legitimate (ham) messages, built as part of the Oasis Infobyte Data Science internship.

## Overview

This project uses the classic **SMS Spam Collection** dataset (5,572 labeled SMS messages) to build and compare two text classifiers:

- **Multinomial Naive Bayes**
- **Logistic Regression**

## Pipeline

1. Data loading and class distribution analysis (spam vs. ham)
2. Text preprocessing: lowercasing, punctuation/digit removal, stopword removal, lemmatization
3. Feature extraction using **TF-IDF** vectorization
4. Stratified train/test split
5. Model training (Naive Bayes + Logistic Regression)
6. Evaluation: accuracy, precision, recall, F1-score, confusion matrix
7. Discussion of why recall matters for spam detection
8. Bonus: WordCloud visualizations for spam vs. ham vocabulary

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.973 | 0.981 | 0.802 | 0.882 |
| Logistic Regression | 0.977 | 0.908 | 0.908 | 0.908 |

## Tech Stack

- Python
- pandas, numpy
- scikit-learn (TF-IDF, Naive Bayes, Logistic Regression)
- NLTK (stopwords, lemmatization)
- matplotlib, seaborn, wordcloud

## Files

- `Email_Spam_Detection.ipynb` — full notebook with code, explanations, and results
- `spam.csv` — dataset (SMS Spam Collection)
- `requirements.txt` — Python dependencies

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Email_Spam_Detection.ipynb
```

You'll also need to download a couple of NLTK resources once:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Author

Hadi Mourad — Data Science Intern @ Oasis Infobyte
