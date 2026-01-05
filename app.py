import streamlit as st
import joblib

# Set up the page appearance
st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 SMS Spam Detector")
st.write("This app uses a Naive Bayes model to check if a message is Spam or Ham (Normal).")

# 1. Load the model and vectorizer
# We use st.cache_resource so it only loads once when the app starts
@st.cache_resource
def load_assets():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_assets()

    # 2. User Input Area
    user_message = st.text_area("Paste the message you want to check:", height=150)

    if st.button("Check for Spam"):
        if not user_message.strip():
            st.warning("Please enter some text first!")
        else:
            # 3. Process the text
            # The model needs the text to be transformed by the vectorizer first
            transformed_text = vectorizer.transform([user_message])
            
            # 4. Predict
            prediction = model.predict(transformed_text)

            # 5. Display the Result
            if prediction[0] == "spam":
                st.error("🚨 **RESULT: SPAM**")
                st.info("This looks like an unwanted or malicious message.")
            else:
                st.success("✅ **RESULT: HAM (Normal)**")
                st.info("This looks like a safe, regular message.")

except FileNotFoundError:
    st.error("Missing files! Ensure 'spam_model.pkl' and 'vectorizer.pkl' are in your GitHub repo.")
except Exception as e:
    st.error(f"An error occurred: {e}")