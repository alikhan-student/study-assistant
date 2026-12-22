import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv(override=True)
client = genai.Client()
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

st.title("📚 Study Assistant")
file = st.file_uploader("Upload notes", type=["pdf", "txt", "png", "jpg"])
q = st.text_input("Ask a question")

if st.button("Ask") and q:
    contents = [f"Explain simply for a student: {q}"]
    if file:
        contents.append(types.Part.from_bytes(
            data=file.getvalue(), mime_type=file.type))
    with st.spinner("Thinking..."):
        for m in MODELS:
            try:
                r = client.models.generate_content(model=m, contents=contents)
                st.markdown(r.text)
                break
            except errors.APIError as e:
                st.warning(f"{m} failed: {e.code}")