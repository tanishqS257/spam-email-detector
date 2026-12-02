"""
Optional web interface (nicer for a demo).

Run:    streamlit run app.py
"""
import streamlit as st

from predict import classify, load_model, top_words

st.set_page_config(page_title="Email Spam Detector", page_icon="📧")
st.title("📧 Email Spam Detector")
st.write("Paste an email below and click **Check**.")

model = load_model()
text = st.text_area("Email content", height=220,
                    placeholder="Paste the email text here...")

if st.button("Check"):
    if not text.strip():
        st.warning("Please paste some email text first.")
    else:
        label, prob = classify(model, text)
        if label == "SPAM":
            st.error(f"🚨 SPAM  ({prob * 100:.1f}% spam chance)")
        else:
            st.success(f"✅ NOT SPAM  ({prob * 100:.1f}% spam chance)")
        st.progress(prob)

        spam_words, ham_words = top_words(model, text)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Spam signals**")
            st.write(", ".join(w for w, _ in spam_words) or "None found")
        with col2:
            st.markdown("**Safe signals**")
            st.write(", ".join(w for w, _ in ham_words) or "None found")
