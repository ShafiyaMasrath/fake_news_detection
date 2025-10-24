# Fake News Detection

This project is a **machine learning application** that detects **fake news**. It classifies news articles as real or fake and provides visualizations to evaluate model performance.

## Features

*   **Fake News Classification:** Predicts whether a news article is real or fake.
*   **Text Preprocessing:** Combines title and content, converts text to TF-IDF vectors.
*   **Model Training:** Uses Logistic Regression to classify news.
*   **Performance Visualization:** Includes Confusion Matrix and ROC Curve.

## Screenshots

**Confusion Matrix:**

![Confusion Matrix](Screenshots/Confusion_matrix.png)

**ROC Curve:**

![ROC Curve](Screenshots/ROC_Curve.png)

## Getting Started

### Prerequisites

* Python 3.x  
* Pandas  
* NumPy  
* Scikit-learn  
* Matplotlib, Seaborn  
* Joblib  

### Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/ShafiyaMasrath/fake_news_detection.git
    ```
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Application

1. Run the script:
    ```bash
    python train.py
    ```
2. Enter a news article when prompted to check if it's fake or true.

## Dataset

Note: The datasets are large and not included in the repo. Please download them manually.
https://www.kaggle.com/datasets/bhavikjikadara/fake-news-detection
After downloading, place the CSV files in the data/ folder
The script will automatically combine and label them.

## Outcome

* Classifies news as real or fake with high accuracy.
* Confusion Matrix shows correct vs incorrect predictions.
* ROC Curve visualizes the model’s ability to distinguish classes.
