import os
import streamlit as st
import fitz
from PIL import Image
import pytesseract
from dotenv import load_dotenv
from groq import Groq
import textwrap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load API key
# -----------------------------
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title="📚 StudyMate AI", layout="wide")
st.title("📚 StudyMate AI - Hackathon Edition")

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📂 Upload & Extract", "❓ Q&A", "📝 Quiz Generator"])

# -----------------------------
# Tab 1: Upload & Extract
# -----------------------------
with tab1:
    st.markdown("<h3 style='color: #4B8BBE;'>📂 Upload your study materials</h3>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload one or more files (PDF, TXT, Images)", 
        type=["pdf","txt","png","jpg","jpeg"], 
        accept_multiple_files=True
    )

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
        st.markdown("### 📖 Extracted Text")
        st.text_area("", text, height=300)

# -----------------------------
# Utility functions
# -----------------------------
def split_text(text, chunk_size=2000):
    return textwrap.wrap(text, chunk_size)

def get_relevant_chunks(question, chunks, top_k=3):
    if not chunks:
        return []
    vectorizer = TfidfVectorizer().fit([question] + chunks)
    vectors = vectorizer.transform([question] + chunks)
    similarities = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    ranked_chunks = sorted(zip(similarities, chunks), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in ranked_chunks[:top_k]]

chunks = split_text(text, chunk_size=2000) if text else []

# -----------------------------
# Tab 2: Q&A with Columns
# -----------------------------
with tab2:
    st.markdown("<h3 style='color: #306998;'>❓ Ask a Question</h3>", unsafe_allow_html=True)
    col1, col2 = st.columns([1,2])

    with col1:
        st.markdown("**📝 Your Question:**")
        question = st.text_input("")
        if st.button("Get Answer") and text and question:
            with st.spinner("🤖 Thinking..."):
                selected_chunks = get_relevant_chunks(question, chunks, top_k=3)
                combined_text = "\n".join(selected_chunks)
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {"role": "system", "content": "You are a helpful study assistant."},
                        {"role": "user", "content": f"Text:\n{combined_text}\n\nQuestion: {question}"}
                    ],
                    temperature=0.2,
                    max_tokens=400
                )
                answer = response.choices[0].message.content

    with col2:
        if 'answer' in locals():
            st.markdown("<div style='background-color:#FFFACD; padding:10px; border-radius:5px;'>"
                        "<h4>💡 Answer:</h4></div>", unsafe_allow_html=True)
            st.write(answer)

# -----------------------------
# Tab 3: Quiz Generator with Columns
# -----------------------------
with tab3:
    st.markdown("<h3 style='color: #FFD43B;'>📝 Generate Quiz</h3>", unsafe_allow_html=True)
    col1, col2 = st.columns([1,2])

    with col1:
        st.markdown("**⚙️ Settings:**")
        num_questions = st.slider("Number of quiz questions:", min_value=5, max_value=20, value=5, step=1)

        if st.button("Generate Quiz") and text:
            with st.spinner("📝 Generating Quiz..."):
                quiz_text = " ".join(chunks[:2])
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {"role": "system", "content": "You are a quiz generator."},
                        {"role": "user", "content": f"Create {num_questions} multiple-choice questions (options A-D) from this text:\n\n{quiz_text}"}
                    ],
                    temperature=0.3,
                    max_tokens=600 + (num_questions*20)
                )
                quiz_content = response.choices[0].message.content

    with col2:
        if 'quiz_content' in locals():
            st.markdown("<div style='background-color:#E0FFFF; padding:10px; border-radius:5px;'>"
                        "<h4>✅ Quiz Generated:</h4></div>", unsafe_allow_html=True)
            st.write(quiz_content)
