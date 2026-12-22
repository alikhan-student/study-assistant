import io
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

load_dotenv(override=True)

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 768
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
EMBED_BATCH_SIZE = 32

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@st.cache_resource
def get_client() -> genai.Client:
    return genai.Client()


def split_into_chunks(
    text: str,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split text into overlapping chunks, breaking on whitespace when possible."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[dict] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + chunk_size // 2:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append({"source": source, "text": piece})
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_chunks(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text from a PDF or TXT upload and split it into chunks."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        all_chunks: list[dict] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            source = f"{filename} (p. {page_num})"
            all_chunks.extend(split_into_chunks(page_text, source))
    else:
        text = file_bytes.decode("utf-8", errors="replace")
        all_chunks = split_into_chunks(text, filename)

    for idx, chunk in enumerate(all_chunks, start=1):
        chunk["id"] = idx
    return all_chunks


def embed_texts(client: genai.Client, texts: list[str]) -> np.ndarray:
    """Embed texts into separate float32 vectors using gemini-embedding-2."""
    vectors: list[list[float]] = []
    config = types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        # Wrap each item in Content so gemini-embedding-2 returns one vector per item.
        contents = [
            types.Content(parts=[types.Part.from_text(text=t)])
            for t in batch
        ]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=config,
        )
        for emb in response.embeddings:
            vectors.append(emb.values)

    return np.asarray(vectors, dtype=np.float32)


@st.cache_data(max_entries=16, show_spinner=False)
def index_document(file_bytes: bytes, filename: str) -> tuple[list[dict], np.ndarray]:
    """Extract, chunk, and embed an uploaded PDF or TXT file."""
    chunks = extract_chunks(file_bytes, filename)
    if not chunks:
        return [], np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    formatted_docs = [
        f"title: {chunk['source']} | text: {chunk['text']}"
        for chunk in chunks
    ]
    embeddings = embed_texts(get_client(), formatted_docs)
    return chunks, embeddings


def find_top_chunks(
    question: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    top_k: int = TOP_K,
) -> list[tuple[dict, float]]:
    """Return the top-k chunks ranked by cosine similarity using NumPy."""
    if not chunks or embeddings.size == 0:
        return []

    formatted_query = f"task: question answering | query: {question}"
    query_vec = embed_texts(get_client(), [formatted_query])[0]

    chunk_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vec)
    denom = chunk_norms * query_norm
    safe_denom = np.where(denom > 0, denom, 1.0)
    scores = np.where(denom > 0, (embeddings @ query_vec) / safe_denom, 0.0)

    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top_indices]


def is_image_upload(uploaded_file) -> bool:
    suffix = Path(uploaded_file.name).suffix.lower()
    mime = uploaded_file.type or ""
    return suffix in IMAGE_SUFFIXES or mime.startswith("image/")


def generate_answer(client: genai.Client, contents: list) -> str | None:
    for model_name in MODELS:
        try:
            response = client.models.generate_content(model=model_name, contents=contents)
            return response.text
        except errors.APIError as err:
            st.warning(f"{model_name} failed: {err.code}")
    st.error("All configured Gemini models failed to respond.", title="Generation failed")
    return None


st.set_page_config(page_title="Study Assistant")
st.title(":material/menu_book: Study assistant")
st.caption("Upload PDF or TXT notes for RAG retrieval, or an image to ask about it directly.")

uploaded_file = st.file_uploader(
    "Upload notes (PDF, TXT, or image)",
    type=["pdf", "txt", "png", "jpg", "jpeg"],
)
question = st.text_input("Ask a question")

if st.button("Ask") and question.strip():
    q = question.strip()
    client = get_client()
    top_chunks: list[tuple[dict, float]] = []
    total_chunks = 0
    contents: list = []

    if uploaded_file is not None and is_image_upload(uploaded_file):
        contents = [
            f"Explain simply for a student: {q}",
            types.Part.from_bytes(
                data=uploaded_file.getvalue(),
                mime_type=uploaded_file.type or "image/png",
            ),
        ]
    elif uploaded_file is not None:
        with st.spinner("Searching your notes..."):
            try:
                chunks, embeddings = index_document(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                )
                total_chunks = len(chunks)
                if not chunks:
                    st.warning(
                        "No readable text was found in this file. Scanned image-only PDFs are not supported yet.",
                        title="No text found",
                    )
                    st.stop()
                top_chunks = find_top_chunks(q, chunks, embeddings, top_k=TOP_K)
            except errors.APIError as err:
                st.error(f"Embedding failed ({err.code}): {err.message}", title="Embedding error")
                st.stop()

        context = "\n\n".join(
            f"[Chunk {chunk['id']} | {chunk['source']}]\n{chunk['text']}"
            for chunk, _ in top_chunks
        )
        prompt = (
            "You are a helpful study assistant. Answer the student's question simply "
            "using ONLY the note excerpts below. If the excerpts do not contain the "
            "answer, say you couldn't find it in the uploaded notes.\n\n"
            f"Note excerpts:\n{context}\n\n"
            f"Question: {q}"
        )
        contents = [prompt]
    else:
        contents = [f"Explain simply for a student: {q}"]

    with st.spinner("Thinking..."):
        answer = generate_answer(client, contents)

    if answer:
        st.markdown(answer)

    if top_chunks:
        with st.expander(f"Chunks used (top {len(top_chunks)} of {total_chunks})"):
            for chunk, score in top_chunks:
                with st.container(border=True):
                    st.caption(
                        f"Chunk {chunk['id']} · {chunk['source']} · Cosine similarity: {score:.3f}"
                    )
                    st.text(chunk["text"])