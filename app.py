import os
import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from groq import Groq
import textwrap

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.title("📚 StudyMate AI (Groq Edition)")

# File upload
uploaded_file = st.file_uploader("Upload PDF/TXT/Images", type=["pdf","txt","png","jpg","jpeg"])

text = ""
if uploaded_file:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        for page in doc:
            text += page.get_text()
    elif name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8")
    elif name.endswith((".png","jpg","jpeg")):
        image = Image.open(uploaded_file).convert("RGB")
        text = pytesseract.image_to_string(image)
    st.text_area("📖 Extracted Text", text, height=200)

# Utility: split into chunks
def split_text(text, chunk_size=2000):
    return textwrap.wrap(text, chunk_size)

# Question Answering
question = st.text_input("❓ Ask a question based on this content:")

if st.button("Get Answer") and text:
    chunks = split_text(text, chunk_size=2000)
    answers = []

    for chunk in chunks[:3]:  # only first 3 chunks to stay under limits
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a helpful study assistant."},
                {"role": "user", "content": f"Text:\n{chunk}\n\nQuestion: {question}"}
            ],
            temperature=0.2,
            max_tokens=300
        )
        answers.append(response.choices[0].message.content)

    st.subheader("💡 Answer")
    st.write(" ".join(answers))

# Quiz Generation
if st.button("Generate Quiz") and text:
    chunks = split_text(text, chunk_size=2000)
    quiz_text = chunks[0]  # only first chunk for quiz to stay safe
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a quiz generator."},
            {"role": "user", "content": f"Create 5 multiple-choice questions (options A-D) from this text:\n\n{quiz_text}"}
        ],
        temperature=0.3,
        max_tokens=500
    )
    st.subheader("📝 Quiz")
    st.write(response.choices[0].message.content)
