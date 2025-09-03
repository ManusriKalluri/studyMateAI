import os
import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from groq import Groq
import textwrap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.title("📚 StudyMate AI (Pro Edition)")

# Multi-file upload
uploaded_files = st.file_uploader(
    "Upload one or more files (PDF/TXT/Images)", 
    type=["pdf","txt","png","jpg","jpeg"], 
    accept_multiple_files=True
)

# Extract text from multiple files
text = ""
if uploaded_files:
    for uploaded_file in uploaded_files:
        name = uploaded_file.name.lower()
        if name.endswith(".pdf"):
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            for page in doc:
                text += page.get_text()
        elif name.endswith(".txt"):
            text += uploaded_file.read().decode("utf-8") + "\n"
        elif name.endswith((".png","jpg","jpeg")):
            image = Image.open(uploaded_file).convert("RGB")
            text += pytesseract.image_to_string(image) + "\n"
    st.text_area("📖 Extracted Text", text, height=200)

# Utility: split into chunks
def split_text(text, chunk_size=2000):
    return textwrap.wrap(text, chunk_size)

chunks = split_text(text, chunk_size=2000) if text else []

# Utility: find most relevant chunks using cosine similarity
def get_relevant_chunks(question, chunks, top_k=3):
    if not chunks:
        return []
    vectorizer = TfidfVectorizer().fit([question] + chunks)
    vectors = vectorizer.transform([question] + chunks)
    similarities = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    ranked_chunks = sorted(
        zip(similarities, chunks), key=lambda x: x[0], reverse=True
    )
    return [chunk for _, chunk in ranked_chunks[:top_k]]

# Question Answering
question = st.text_input("❓ Ask a question based on this content:")

if st.button("Get Answer") and text:
    selected_chunks = get_relevant_chunks(question, chunks, top_k=3)
    combined_text = "\n".join(selected_chunks)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # Groq model
        messages=[
            {"role": "system", "content": "You are a helpful study assistant."},
            {"role": "user", "content": f"Text:\n{combined_text}\n\nQuestion: {question}"}
        ],
        temperature=0.2,
        max_tokens=400
    )
    st.subheader("💡 Answer")
    st.write(response.choices[0].message.content)

# Quiz Generation
num_questions = st.slider("Number of quiz questions:", 5, 20, 5)

if st.button("Generate Quiz") and text:
    quiz_text = " ".join(chunks[:2])  # first two chunks for quiz
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a quiz generator."},
            {"role": "user", "content": f"Create {num_questions} multiple-choice questions (options A-D) from this text:\n\n{quiz_text}"}
        ],
        temperature=0.3,
        max_tokens=600 + (num_questions*20)  # slightly larger token limit for more questions
    )
    st.subheader("📝 Quiz")
    st.write(response.choices[0].message.content)
from fpdf import FPDF

# Create PDF
pdf = FPDF()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.set_font("Arial", size=12)
for line in quiz_content.split('\n'):
    pdf.multi_cell(0, 8, line)

pdf_file_path = "quiz.pdf"
pdf.output(pdf_file_path)

