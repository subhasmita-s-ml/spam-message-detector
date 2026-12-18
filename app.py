import streamlit as st
import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("Spam Message Detector")
st.write("Paste a message below and check whether it looks like spam.")

message = st.text_area("Your message:")

if st.button("Check"):
    if message.strip() == "":
        st.warning("Please type a message first.")
    else:
        vec = vectorizer.transform([message])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0][1]

        if pred == 1:
            st.error(f"SPAM (confidence: {prob:.0%})")
        else:
            st.success(f"Not spam (spam probability: {prob:.0%})")