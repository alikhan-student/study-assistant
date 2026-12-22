"""Upload PDF notes from notes/ into a persistent Gemini File Search store."""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors

NOTES_DIR = Path("notes")
STORE_FILE = Path(".store_name")
STORE_DISPLAY_NAME = "study-assistant-notes"
EMBEDDING_MODEL = "models/gemini-embedding-2"


def get_client() -> genai.Client:
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set.")
        print("Copy .env.example to .env and add your key from Google AI Studio.")
        sys.exit(1)
    return genai.Client()


def get_or_create_store(client: genai.Client) -> str:
    if STORE_FILE.exists():
        saved_name = STORE_FILE.read_text(encoding="utf-8").strip()
        if saved_name:
            try:
                client.file_search_stores.get(name=saved_name)
                print(f"Using existing store: {saved_name}")
                return saved_name
            except errors.APIError as err:
                if err.code != 404:
                    raise
                print("Saved store was not found on the server. Creating a new one...")

    store = client.file_search_stores.create(
        config={
            "display_name": STORE_DISPLAY_NAME,
            "embedding_model": EMBEDDING_MODEL,
        }
    )
    STORE_FILE.write_text(store.name, encoding="utf-8")
    print(f"Created new store: {store.name}")
    return store.name


def get_indexed_filenames(client: genai.Client, store_name: str) -> set[str]:
    indexed: set[str] = set()
    for doc in client.file_search_stores.documents.list(parent=store_name):
        if doc.display_name:
            indexed.add(doc.display_name)
    return indexed


def upload_pdf(client: genai.Client, store_name: str, pdf_path: Path) -> None:
    print(f"Uploading {pdf_path.name}...", end=" ", flush=True)
    operation = client.file_search_stores.upload_to_file_search_store(
        file=str(pdf_path),
        file_search_store_name=store_name,
        config={"display_name": pdf_path.name},
    )

    while not operation.done:
        time.sleep(5)
        operation = client.operations.get(operation)

    if getattr(operation, "error", None):
        print(f"FAILED: {operation.error}")
    else:
        print("done.")


def main() -> None:
    NOTES_DIR.mkdir(exist_ok=True)
    pdf_files = sorted(NOTES_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in '{NOTES_DIR}/'.")
        print("Add one or more .pdf files to notes/ and run `python ingest.py` again.")
        return

    client = get_client()
    store_name = get_or_create_store(client)
    already_indexed = get_indexed_filenames(client, store_name)

    uploaded = 0
    skipped = 0
    for pdf_path in pdf_files:
        if pdf_path.name in already_indexed:
            print(f"Skipping {pdf_path.name} (already indexed).")
            skipped += 1
            continue
        upload_pdf(client, store_name, pdf_path)
        uploaded += 1

    print(f"\nFinished! Uploaded: {uploaded}, Skipped: {skipped}.")
    print("You can now run `python ask.py` or `python quiz.py`.")


if __name__ == "__main__":
    main()
