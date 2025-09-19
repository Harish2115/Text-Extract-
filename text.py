import streamlit as st
from io import BytesIO
import re
import textwrap

st.set_page_config(page_title="PDF Q/A (local)", layout="wide")
st.title("PDF Q/A")

def extract_text(pdf_bytes: bytes) -> str:
    """Try PyPDF2 then pdfplumber to extract selectable text."""
    text = ""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(BytesIO(pdf_bytes))
        pages = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        text = "\n\n".join(pages).strip()
        if text:
            return text
    except Exception:
        pass
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for p in pdf.pages:
                pages.append(p.extract_text() or "")
        text = "\n\n".join(pages).strip()
        if text:
            return text
    except Exception:
        pass
    return ""

def split_sentences(text: str):
    parts = re.split(r'(?<=[\.\?\!])\s+|\n+', text)
    sents = [p.strip().replace("\n", " ") for p in parts if p.strip()]
    return sents

def rank_by_tfidf(question: str, sentences, top_k=3):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(stop_words="english").fit(sentences + [question])
        S = vec.transform(sentences)
        qv = vec.transform([question])
        sims = cosine_similarity(qv, S)[0]
        idxs = sims.argsort()[::-1][:top_k]
        return [(int(i), float(sims[i]), sentences[i]) for i in idxs], sims
    except Exception:
        return None, None

def rank_by_overlap(question: str, sentences, top_k=3):
    qwords = [w.lower() for w in re.findall(r'\w+', question) if len(w) > 2]
    if not qwords:
        # return first sentences if question is empty or too short
        return [(i, 0.0, sentences[i]) for i in range(min(top_k, len(sentences)))], [0.0]*len(sentences)
    scores = []
    for s in sentences:
        sl = s.lower()
        scores.append(sum(1 for w in qwords if w in sl))
    import numpy as np
    arr = np.array(scores, dtype=float)
    idxs = arr.argsort()[::-1][:top_k]
    return [(int(i), float(arr[i]), sentences[i]) for i in idxs], arr

# --- UI ---
uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
with st.form("qa_form"):
    question = st.text_input("Type your question here")
    submit = st.form_submit_button("Send")

if uploaded is None:
    st.info("Upload a PDF to begin. The app extracts selectable text (no OCR).")
    st.stop()

pdf_bytes = uploaded.read()
st.write(f"Uploaded: {uploaded.name} — {len(pdf_bytes)} bytes")

with st.spinner("Extracting text..."):
    text = extract_text(pdf_bytes)

if not text:
    st.error("No selectable text extracted from the PDF. If your PDF is scanned (images), OCR is required.")
    st.stop()

st.success(f"Extracted {len(text)} characters")
# (no preview shown as requested)

sentences = split_sentences(text)
if not sentences:
    st.error("No sentences found in the document.")
    st.stop()

def make_one_line(s: str, width: int = 140):
    # normalize whitespace then shorten
    s_norm = " ".join(s.split())
    return textwrap.shorten(s_norm, width=width, placeholder="...")

if submit:
    if not question or not question.strip():
        st.warning("Please type a question before pressing Send.")
    else:
        # try TF-IDF ranking first
        top_k = 3
        results, sims = rank_by_tfidf(question, sentences, top_k=top_k)
        method = "tfidf"
        if results is None:
            results, sims = rank_by_overlap(question, sentences, top_k=top_k)
            method = "overlap"

        # pick best sentence as answer
        best_idx, best_score, best_sent = results[0]

        # produce single-line concise answer
        one_line_answer = make_one_line(best_sent, width=140)

        st.markdown(f"**Ranking method used:** `{method}`")
        st.markdown("### Answer (one line)")
        if best_score <= 0:
            st.info("Low confidence match — try rephrasing or use exact wording from the document.")
        st.write(one_line_answer)

        # optional: show full supporting sentence(s) in an expander
        with st.expander("Show full best sentence and top matches"):
            st.markdown("**Best full sentence (source):**")
            st.write(best_sent)
            st.markdown("**Top matches (for context):**")
            for idx, score, sent in results:
                st.markdown(f"- **[{idx}] score={score:.4f}**")
                st.write(sent)

        # helpful tip
        st.caption("Tip: If the one-line answer is off, try copying a sentence from the document into the question box and Send (this checks exact-match).")


