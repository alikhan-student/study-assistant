from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv(override=True)
client = genai.Client()
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

while True:
    q = input("\nAsk (or 'quit'): ")
    if q.lower() == "quit":
        break
    for m in MODELS:
        try:
            r = client.models.generate_content(
                model=m,
                contents=f"Explain simply for a student: {q}",
            )
            print(r.text)
            break
        except errors.APIError as e:
            print(f"{m} failed: {e.code}")