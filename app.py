import streamlit as st
from model import predict, train

st.title("Spam Message Detector")


@st.cache_resource  # train once, not on every click
def load_model():
    vectorizer, model, _, _ = train()
    return vectorizer, model


vectorizer, model = load_model()
message = st.text_area("Paste a message")

if st.button("Check"):
    if not message.strip():
        st.warning("Please enter a message.")
    else:
        label, spam_probability = predict(vectorizer, model, message)
        if label == "spam":
            st.error("SPAM")
        else:
            st.success("NOT SPAM")
        st.write(f"Spam probability: {spam_probability:.1%}")
