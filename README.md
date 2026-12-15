# Fake News Detection with Machine Learning

## Project Overview

This project explores the use of machine learning and Natural Language Processing (NLP) to classify news articles as either **Fake** or **Real**.

The goal was not just to build a classification model, but also to investigate data leakage, evaluate model performance, and understand what patterns the model actually learns.

## Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression

## Dataset

The project uses the [Fake and Real News Dataset from Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).

The dataset contains two files:

- `Fake.csv` – Fake news articles.
- `True.csv` – Real news articles.

Place both files inside a folder named `data`.

## Project Workflow

1. Data loading and labeling
2. Exploratory Data Analysis (EDA)
3. Investigation of data leakage
4. Text cleaning and preprocessing
5. Duplicate removal
6. Train-test splitting (80/20)
7. TF-IDF feature extraction
8. Logistic Regression model training
9. Model evaluation
10. Model interpretation and testing

## Model Performance

A Logistic Regression classifier was trained using TF-IDF features.

The model achieved approximately **98% accuracy** on the test dataset.

However, further investigation revealed that the model primarily learned writing styles and source-related patterns rather than the factual accuracy of news articles.

For example, a false claim written in a formal news-reporting style was classified as real with high confidence.

This demonstrates that high model accuracy does not necessarily mean a model understands the problem it is designed to solve.

## Key Findings

- Identified data leakage in the `subject` column.
- Discovered and removed Reuters-related patterns that could act as shortcuts.
- Identified 631 empty articles and removed them.
- Removed duplicate articles.
- Investigated the words most strongly associated with each prediction class.
- Found that the model behaves more like a source-style detector than a reliable fact-checking system.

## Limitations

- The dataset mainly contains US political news from 2016–2017.
- The model detects writing patterns rather than verifying factual claims.
- Evaluation was based on a single train-test split.
- Generalization to other topics and news sources has not been established.

## Future Improvements

- Compare Logistic Regression with Naive Bayes and Random Forest.
- Introduce cross-validation.
- Test on additional datasets such as LIAR and WELFake.
- Experiment with transformer models such as DistilBERT.
- Perform further error analysis.
- Develop a simple interactive application using Streamlit.

## Project Structure

```text
fake-news-detection/
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
├── fake_news_detection.ipynb
│
└── README.md
```

## Author

**Rejoice Okorie**

GitHub: https://github.com/Rejoice-Okorie/fake-news-detection.git
