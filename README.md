# 🤖 AI Customer Support System

An end-to-end Machine Learning and NLP application that classifies customer support messages, predicts customer intents, and retrieves relevant support responses.

## 📌 Project Overview

The AI Customer Support System uses Natural Language Processing (NLP) and Machine Learning to understand customer messages and identify their intent.

The application predicts the customer's intent and category, searches for a relevant response from a prepared dataset, and recommends human support when no sufficiently relevant response is found.

## ✨ Features

- Customer message preprocessing and text cleaning.
- Intent classification using Logistic Regression.
- Word-level and character-level TF-IDF feature extraction.
- Customer support category prediction.
- ML prediction confidence display.
- Similarity-based response retrieval.
- Similarity threshold and fallback mechanism.
- Placeholder detection and warnings.
- FastAPI backend.
- Streamlit interactive frontend.

## 🧠 Machine Learning Workflow

1. Dataset loading and exploration.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Train-test splitting using StratifiedGroupKFold.
5. Word-level TF-IDF feature extraction.
6. Character-level TF-IDF feature extraction.
7. Feature combination.
8. Logistic Regression model training.
9. Model evaluation.
10. Model saving using Joblib.

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Feature extraction | Word TF-IDF + Character TF-IDF |
| Training samples | 21,498 |
| Testing samples | 5,374 |
| Test accuracy | 99.89% |
| Number of intents | 27 |
| Number of categories | 11 |

*Note: The reported accuracy is from the project's test split. Further evaluation on independent real-world customer messages is recommended.*

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF
- Logistic Regression
- SciPy
- Joblib
- FastAPI
- Streamlit
- Requests

## 📂 Project Structure

```text
AI-Customer-Support-System/
│
├── notebooks/
│   └── customer_support_model.pkl
│
├── app.py
├── frontend.py
├── customer_support_responses.csv
├── Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd AI-Customer-Support-System
```

Install the required libraries:

```bash
py -m pip install pandas numpy scikit-learn scipy joblib fastapi uvicorn streamlit requests
```

Make sure the model and response CSV paths in `app.py` point to the correct files on your computer.

## 🚀 Running the Application

### 1. Start the FastAPI backend

```bash
py -m uvicorn app:app --reload
```

API address:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### 2. Start the Streamlit frontend

Open another terminal and execute:

```bash
py -m streamlit run frontend.py
```

Frontend address:

http://localhost:8501

## 🔍 Example Prediction

**Customer Message:**

"I want to track my order"

**Predicted Intent:**

`track_order`

**Predicted Category:**

`ORDER`

**ML Prediction Confidence:**

82.84%

**Similarity Score:**

0.4820

The application retrieves a relevant customer support response from the dataset.

## 🔄 Application Architecture

```text
Customer Message
       |
       v
Streamlit Frontend
       |
       v
FastAPI Backend
       |
       v
Text Preprocessing
       |
       v
ML Intent Classification
       |
       v
Category Prediction
       |
       v
TF-IDF Response Retrieval
       |
       v
Similarity Threshold Check
       |
       v
Suggested Response / Human Support
```

## ⚠️ Limitations

- Responses are retrieved from a static dataset.
- The application does not access live order, payment, refund, or invoice systems.
- Dataset responses may contain placeholders that require manual replacement.
- Low-confidence predictions should be reviewed.
- Real-world deployment requires further testing, monitoring and security improvements.

## 🎯 Future Improvements

- Integrate a real customer support database.
- Connect live order and refund tracking APIs.
- Add multilingual customer support.
- Improve response relevance using semantic embeddings.
- Deploy the application to a cloud platform.
- Add user authentication and conversation history.

## 👨‍💻 Author

**Balaga Jagadish**

Machine Learning | NLP | Python | Data Analytics
