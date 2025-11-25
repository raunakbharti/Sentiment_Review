from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel,Field
import streamlit as st
import os

key=os.getenv('gemini_key')

llm=ChatGoogleGenerativeAI(model='gemini-2.5-flash',api_key=key)

class Review(BaseModel):
    review:str=Field(description="actual review given as prompt")
    sentiment:str=Field(description="either Positive or Negative or Neutral")

llm_structure=llm.with_structured_output(Review)

st.sidebar.image("D:/Gen AI/Gen AI/image.png")

with st.sidebar.expander("💡 About Sentiment App"):
    st.write("""
This app uses an **LLM-based Sentiment Analyzer** to classify customer 
reviews as **Positive, Negative, or Neutral**.

It helps businesses understand customer emotions more accurately.
""")
    
with st.sidebar.expander("📊 Why Sentiment Analysis?"):
    st.write("""
- Understand customer feelings  
- Improve product quality  
- Detect negative feedback early  
- Automate feedback reading 
""")
    
with st.sidebar.expander("📞 Contact Us"):
    st.write("📱 **Phone:** 999999999")
    st.write("📧 **Email:** aaaa@gmail.com")

with st.sidebar.expander("🆘 Help"):
    st.write("🔹 Enter a review in the text box.")
    st.write("🔹 Click **Predict Sentiment** to analyze emotion.")
    st.write("🔹 Output shows: Positive / Negative / Neutral.")
    st.write("🔹 Upload .txt/.csv for bulk predictions.")
    st.write("🔹 For issues, contact: **support@example.com**")

st.markdown("""
    <div style='background-color: white; color: black; padding: 10px 15px; border-radius: 10px; text-align: center;'>
        <h1 style='margin: 0;'>
            📝 (Customer Review Sentiment)
        </h1>
""", unsafe_allow_html=True)

st.write("Enter any review below and click **Predict Sentiment**.")

review_text=st.text_area("Enter Review")

def get_emoji(sentiment: str):
    s=sentiment.lower()
    if "positive" in s:
        return "👍"
    elif "negative" in s:
        return "👎"
    else:
        return "😐"

if st.button("Predict Sentiment"):
    if review_text.strip() == "":
        st.warning("Please enter a review!")
    else:
        result=llm_structure.invoke(review_text)

        emoji=get_emoji(result.sentiment)

        st.header("🔍 Prediction Result")
        st.write("**Review:**", result.review)
        st.write("**Sentiment:**", f"{emoji} {result.sentiment}")


    
