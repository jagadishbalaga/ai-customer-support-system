
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="AI Customer Support System",
    page_icon="🤖",
    layout="centered"
)

# Application heading
st.title("🤖 AI Customer Support System")

st.write(
    "Classify customer support messages "
    "using Machine Learning."
)

st.divider()

# Customer input
st.subheader("Enter Customer Message")

message = st.text_area(
    "Customer Message",
    placeholder="Example: I want to track my order",
    height=120
)

# Prediction button
if st.button("🔍 Predict Intent", use_container_width=True):

    if not message.strip():
        st.warning("please enter a customer message.")

    elif len(message.strip()) < 5:
        st.warning(
            "please enter a more details message "
            "so the system can understand your request."
        )
    else:
        try:
            with st.spinner("Analyzing customer message..."):

                response = requests.post(
                    "http://127.0.0.1:8000/predict",
                    json={"message": message},
                    timeout=15
                )

            if response.status_code == 200:

                result = response.json()

                st.success("Prediction completed successfully!")

                st.divider()

                # Prediction Results
                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        label="Predicted Intent",
                        value=result["predicted_intent"]
                    )

                with col2:
                    st.metric(
                        label="Predicted Category",
                        value=result["predicted_category"]
                    )

                
                # ML Prediction Confidence
                confidence_score = float(result["confidence_score"])

                st.metric(
                        label="ML Prediction Confidence",
                        value=f"{confidence_score:.2%}"
                    )

                st.progress(
                     min(max(confidence_score, 0.0), 1.0)
                    )


                # Response Retrieval Details
                st.divider()

                st.subheader("🔎 Response Retrieval Details")

                st.write("**Matched Instruction:**")
                st.info(result["matched_instruction"])

                st.write("**Similarity Score:**")
                st.metric(
                    label="Text Similarity",
                    value=f"{result['similarity_score']:.4f}"
                )

                
                # Suggested Customer Support Response
                suggested_response = result["suggested_response"]
                similarity_score = result["similarity_score"]

                st.subheader("💬 Suggested Customer Support Response")

                if similarity_score >= 0.25:

                    st.success("Relevant response found in the dataset.")

                    
                    if "{{" in suggested_response and "}}" in suggested_response:

                        st.warning(
                                 "⚠️ This is a template response. "
                                "It contains placeholders that have not been filled in."
                                )

                        st.info(
                        "Please replace all placeholder values, such as "
                        "{{Order Number}}, {{Website URL}}, and "
                        "{{Customer Support Phone Number}}, with verified "
                        "customer information before sending."
                        )


                    st.success(suggested_response)

                else:

                    st.warning(
                        "No sufficiently relevant response was found. "
                        "Human customer support is recommended."
                    )

                    st.info(suggested_response)

                
 
                # Preprocessing Details
                with st.expander("View preprocessing details"):

                    st.write("Original Message:")
                    st.write(result["customer_message"])

                    st.write("Cleaned Message:")
                    st.write(result["cleaned_message"])

            else:
                st.error("API returned an error.")

        except requests.exceptions.ConnectionError:
            st.error("FastAPI server is not running.")

        except requests.exceptions.Timeout:
            st.error("The API request timed out.")
