import re
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load trained ML model
model = joblib.load(
    r"C:\Users\user\Documents\Data analysis projects\python_projects_new\customer_support_ai1_dl_ml\notebooks\customer_support_model.pkl"
)

# Load the customer support response dataset
response_df = pd.read_csv(
    r"C:\Users\user\Documents\Data analysis projects\python_projects_new\customer_support_ai1_dl_ml\customer_support_responses.csv"
)

print("Response dataset loaded:", response_df.shape)

# Create TF-IDF vectorizer for response retrieval
response_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1
)


def get_suggested_response(message, predictied_intent):

    # get only record matching the predicted intent
    matching_rows = response_df[
        response_df["intent"] == predict_intent
    ]



def get_suggested_response(message, predicted_intent):

    # Get only records matching the predicted intent
    matching_rows = response_df[
        response_df["intent"] == predicted_intent
    ]

    # Get the corresponding TF-IDF vectors
    matching_vectors = response_tfidf[
        matching_rows.index
    ]

    # Convert customer message into TF-IDF
    message_tfidf = response_vectorizer.transform(
        [clean_text(message)]
    )

    # Calculate similarity
    similarities = cosine_similarity(
        message_tfidf,
        matching_vectors
    ).flatten()

    # Find the closest instruction
    best_match_index = similarities.argmax()

    # Retrieve the closest match
    best_score = float(similarities[best_match_index])

    best_instruction = matching_rows.iloc[
        best_match_index
    ]["instruction"]

    best_response = matching_rows.iloc[
        best_match_index
    ]["response"]

    # Apply similarity threshold
    similarity_threshold = 0.25

    if best_score < similarity_threshold:

        best_response = (
            "I'm sorry, but I couldn't find a sufficiently "
            "relevant response. Please contact a human "
            "support agent for further assistance."
        )

    return best_response, best_instruction, best_score

    
# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\{\{.*?\}\}", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Convert all instructions into numerical features
response_tfidf = response_vectorizer.fit_transform(
    response_df["instruction"].apply(clean_text)
)

print("Response TF-IDF shape:", response_tfidf.shape)



# Map each intent to its category
intent_to_category = {
    'cancel_order': 'ORDER',
    'change_order': 'ORDER',
    'change_shipping_address': 'SHIPPING',
    'check_cancellation_fee': 'CANCEL',
    'check_invoice': 'INVOICE',
    'check_payment_methods': 'PAYMENT',
    'check_refund_policy': 'REFUND',
    'complaint': 'FEEDBACK',
    'contact_customer_service': 'CONTACT',
    'contact_human_agent': 'CONTACT',
    'create_account': 'ACCOUNT',
    'delete_account': 'ACCOUNT',
    'delivery_options': 'DELIVERY',
    'delivery_period': 'DELIVERY',
    'edit_account': 'ACCOUNT',
    'get_invoice': 'INVOICE',
    'get_refund': 'REFUND',
    'newsletter_subscription': 'SUBSCRIPTION',
    'payment_issue': 'PAYMENT',
    'place_order': 'ORDER',
    'recover_password': 'ACCOUNT',
    'registration_problems': 'ACCOUNT',
    'review': 'FEEDBACK',
    'set_up_shipping_address': 'SHIPPING',
    'switch_account': 'ACCOUNT',
    'track_order': 'ORDER',
    'track_refund': 'REFUND'
}


# Create FastAPI application
app = FastAPI(
    title="AI Customer Support Intent Classification API",
    description="Predicts customer support ticket intents using Machine Learning",
    version="1.0"
)

# Define input format
class TicketRequest(BaseModel):
    message: str

# Prediction endpoint

@app.post("/predict")
def predict_intent(request: TicketRequest):

    # Step 1: Clean the customer message
    cleaned_message = clean_text(request.message)

    # Step 2: Predict the intent
    prediction = model.predict([cleaned_message])

    predicted_intent = prediction[0]

    # calculation ml prediction confidence
    prediction_probability = model.predict_proba(
        [cleaned_message]
    )[0]

    confidence_score = float(
        prediction_probability.max()
    )

    # Step 3: Predict the category
    predicted_category = intent_to_category[predicted_intent]

    # Step 4: Retrieve a suitable support response
    best_response, matched_instruction, similarity_score = get_suggested_response(
        request.message,
        predicted_intent
    )

    # Step 5: Return all results
    return {
        "customer_message": request.message,
        "cleaned_message": cleaned_message,
        "predicted_intent": predicted_intent,
        "predicted_category": predicted_category,
        "matched_instruction": matched_instruction,
        "similarity_score": similarity_score,
        "suggested_response": best_response,
        "matched_instruction": matched_instruction,
        "similarity_score": similarity_score,
        "suggested_response": best_response,
        "confidence_score": confidence_score,
    }


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Support Intent Classification API is running"
    }