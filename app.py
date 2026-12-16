import streamlit as st
from model.predict import inference

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")
st.title("📧 Spam Email Detector")
st.write("Enter an email or SMS message below to classify it as **Spam** or **Ham**.")

user_input = st.text_area("Message Text", height=150)

if st.button("Classify"):
    if user_input.strip():
        label, confidence = inference(user_input)
        if label == "Spam":
            st.error(f"🚨 Prediction: {label} (Confidence: {confidence:.2%})")
        else:
            st.success(f"✅ Prediction: {label} (Confidence: {confidence:.2%})")
    else:
        st.warning("Please enter a message first.")