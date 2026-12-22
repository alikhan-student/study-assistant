"""Ask questions answered strictly from your uploaded PDF notes, with sources."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

MODEL = "gemini-3.8-flash"
STORE_FILE = Path(".store_name")

SYSTEM_INSTRUCTION = """You are a strict, helpful study assistant for a student.
Answer the student's question using ONLY information found in the retrieved notes via File Search.
Do NOT use outside knowledge, guess, or fill in missing details.
If the notes do not contain enough information to answer the question, reply:
"I couldn't find that in your notes."
Keep your answers clear, concise, and student-friendly."""


def load_store_and_client() -> tuple[genai.Client, str]:
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set.")
        print("Copy .env.example to .env and add your key from Google AI Studio.")
        sys.exit(1)

    if not STORE_FILE.exists():
        print("Error: No File Search store found yet.")
        print("Add PDFs to notes/ and run `python ingest.py` first.")
        sys.exit(1)

    store_name = STORE_FILE.read_text(encoding="utf-8").strip()
    if not store_name:
        print("Error: .store_name is empty. Run `python ingest.py` again.")
        sys.exit(1)

    return genai.Client(), store_name


def format_snippet(text: str | None, max_len: int = 120) -> str:
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def extract_answer_and_sources(interaction) -> tuple[str, list[str]]:
    answer_parts: list[str] = []
    seen_sources: set[tuple[str, int | None, str]] = set()
    sources: list[str] = []

    for step in interaction.steps or []:
        if step.type != "model_output":
            continue
        for block in step.content or []:
            if block.type != "text":
                continue
            if block.text:
                answer_parts.append(block.text)
            for annotation in block.annotations or []:
                if annotation.type != "file_citation":
                    continue
                file_name = annotation.file_name or "Unknown file"
                page = annotation.page_number
                snippet = format_snippet(annotation.source)
                key = (file_name, page, snippet)
                if key in seen_sources:
                    continue
                seen_sources.add(key)

                label = file_name
                if page is not None:
                    label += f" (p. {page})"
                if snippet:
                    label += f': "{snippet}"'
                sources.append(label)

    answer = "".join(answer_parts).strip() or (interaction.output_text or "").strip()
    return answer, sources


def ask_question(client: genai.Client, store_name: str, question: str) -> None:
    interaction = client.interactions.create(
        model=MODEL,
        input=question,
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[
            {
                "type": "file_search",
                "file_search_store_names": [store_name],
            }
        ],
        generation_config={
            "thinking_level": "low",
        },
    )

    answer, sources = extract_answer_and_sources(interaction)
    print(f"\nAnswer:\n{answer}")

    if sources:
        print("\nSources:")
        for source in sources:
            print(f" - {source}")


def main() -> None:
    client, store_name = load_store_and_client()

    # Single-question mode: python ask.py "What is ...?"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
        ask_question(client, store_name, question)
        return

    # Interactive mode: python ask.py
    print("Study Assistant (type 'exit' or 'quit' to stop)\n")
    while True:
        try:
            question = input("Ask your notes > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        ask_question(client, store_name, question)
        print()


if __name__ == "__main__":
    main()
