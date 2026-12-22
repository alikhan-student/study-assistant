"""Generate a 5-question multiple-choice (A-D) quiz from your notes and check your answers."""

import os
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

MODEL = "gemini-3.8-flash"
STORE_FILE = Path(".store_name")
NUM_QUESTIONS = 5

SYSTEM_INSTRUCTION = """You are a helpful study quiz generator for a student.
Create multiple-choice questions strictly from the student's uploaded notes via File Search.
Do NOT invent facts from outside knowledge.
Each question must have exactly 4 plausible options (A, B, C, D), exactly one correct letter,
a brief explanation grounded in the notes, and the source file name (and page if known)."""


class QuizQuestion(BaseModel):
    question: str = Field(description="A clear study question grounded in the notes.")
    option_a: str = Field(description="Text for choice A (without the 'A)' prefix).")
    option_b: str = Field(description="Text for choice B (without the 'B)' prefix).")
    option_c: str = Field(description="Text for choice C (without the 'C)' prefix).")
    option_d: str = Field(description="Text for choice D (without the 'D)' prefix).")
    correct_letter: Literal["A", "B", "C", "D"] = Field(
        description="The single correct option letter."
    )
    explanation: str = Field(
        description="Short explanation of why the correct option is right, based on the notes."
    )
    source: str = Field(
        description="Source note filename (and page number if available)."
    )


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(
        description=f"Exactly {NUM_QUESTIONS} multiple-choice questions from the notes."
    )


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


def generate_quiz(client: genai.Client, store_name: str, topic: str | None) -> list[QuizQuestion]:
    if topic:
        prompt = (
            f"Create {NUM_QUESTIONS} multiple-choice (A-D) quiz questions strictly from my notes "
            f"focusing on the topic: {topic}. Cover key concepts and vary which letter is correct."
        )
    else:
        prompt = (
            f"Create {NUM_QUESTIONS} multiple-choice (A-D) quiz questions strictly from my notes. "
            "Cover key concepts across the material and vary which letter is correct."
        )

    interaction = client.interactions.create(
        model=MODEL,
        input=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[
            {
                "type": "file_search",
                "file_search_store_names": [store_name],
            }
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": Quiz.model_json_schema(),
        },
    )

    if not interaction.output_text:
        print("Error: Model returned an empty response. Make sure your notes have readable text.")
        sys.exit(1)

    quiz = Quiz.model_validate_json(interaction.output_text)
    return quiz.questions[:NUM_QUESTIONS]


def prompt_choice() -> str | None:
    while True:
        try:
            answer = input("Your answer (A/B/C/D, or Q to quit): ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            return None

        if answer == "Q":
            return None
        if answer in {"A", "B", "C", "D"}:
            return answer
        print("Please enter A, B, C, D, or Q.")


def main() -> None:
    client, store_name = load_store_and_client()
    topic = " ".join(sys.argv[1:]).strip() or None

    print("Generating your 5-question quiz from your notes...\n")
    questions = generate_quiz(client, store_name, topic)

    if not questions:
        print("No questions were generated. Check that your PDFs are indexed in notes/.")
        return

    score = 0
    missed: list[tuple[int, QuizQuestion]] = []

    for i, q in enumerate(questions, start=1):
        print(f"Question {i}/{len(questions)}: {q.question}")
        print(f"  A) {q.option_a}")
        print(f"  B) {q.option_b}")
        print(f"  C) {q.option_c}")
        print(f"  D) {q.option_d}")

        choice = prompt_choice()
        if choice is None:
            print("\nQuiz stopped early.")
            return

        if choice == q.correct_letter:
            score += 1
            print(f"Correct! {q.explanation}")
        else:
            missed.append((i, q))
            print(f"Not quite. The correct answer is {q.correct_letter}. {q.explanation}")
        print(f"Source: {q.source}\n")

    print(f"Final score: {score}/{len(questions)}")
    if missed:
        print("\nTopics to review:")
        for idx, q in missed:
            print(f" - Q{idx}: {q.question} (Answer: {q.correct_letter}, Source: {q.source})")
    else:
        print("Great job — you got them all right!")


if __name__ == "__main__":
    main()
