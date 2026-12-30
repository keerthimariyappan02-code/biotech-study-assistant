import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "gemini-3.5-flash-lite"  # if this fails, try "gemini-3.5-flash-lite"

# Prompt engineering: these instructions control how the AI behaves
INSTRUCTIONS = """You are a friendly biotechnology tutor.
Use the search_notes tool before answering questions about the notes.
Use the overview tool when asked for a summary or a quiz on the whole document.
Explain in simple English with an example.
If the answer is not in the notes, say so clearly."""

st.title("🧬 Biotech Study Assistant")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

file = st.file_uploader("Upload your notes (PDF or TXT)", type=["pdf", "txt"])
if not file:
    st.info("Upload a file to begin.")
    st.stop()

if file.name.lower().endswith(".pdf"):
    text = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
else:
    text = file.getvalue().decode("utf-8", errors="ignore")

if not text.strip():
    st.error("No text found. Scanned or photo PDFs won't work.")
    st.stop()

# RAG: split the notes into overlapping pieces
chunks = [text[i:i + 1000] for i in range(0, len(text), 800)]


# Tools: the AI agent decides when to call these
def search_notes(query: str) -> str:
    """Find the parts of the student's notes most relevant to the query."""
    vectors = TfidfVectorizer().fit_transform(chunks + [query])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    best = scores.argsort()[::-1][:4]
    return "\n---\n".join(chunks[i] for i in best)


def overview() -> str:
    """Return the beginning of the notes, for summaries and quizzes."""
    return text[:20000]


if st.session_state.get("file") != file.name:
    st.session_state.file = file.name
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["text"])

question = st.chat_input("Ask a question, or type 'quiz me'")
if question:
    st.chat_message("user").write(question)
    history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["text"])],
        )
        for m in st.session_state.messages
    ]
    try:
        with st.spinner("Thinking..."):
            chat = client.chats.create(
                model=MODEL,
                history=history,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCTIONS,
                    tools=[search_notes, overview],
                ),
            )
            answer = chat.send_message(question).text
        st.chat_message("assistant").write(answer)
        st.session_state.messages += [
            {"role": "user", "text": question},
            {"role": "assistant", "text": answer},
        ]
    except Exception as e:
        st.error(f"Something went wrong: {e}")
