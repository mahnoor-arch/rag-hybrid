import os
import sys
import time
import requests
from dotenv import load_dotenv
from retrieve import retrieve

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
URL = "https://api.groq.com/openai/v1/chat/completions"


def ask_llm(prompt):
    """Send the prompt to the LLM and return its reply text."""
    for attempt in range(4):
        response = requests.post(
            URL,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=60,
        )
        if response.status_code == 429:          # told to slow down
            wait = 10 * (attempt + 1)
            print(f"  Rate limit reached. Waiting {wait} seconds...")
            time.sleep(wait)
            continue
        if not response.ok:
            return f"[LLM error {response.status_code}] {response.text}"
        return response.json()["choices"][0]["message"]["content"]
    return "[LLM error] Rate limit did not clear after several tries."

def build_prompt(question, hits):
    """Paste the retrieved chunks and the question into one message."""
    context = "\n\n".join(
        f"[{i}] (source: {h['source']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    return (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say you could not find it. "
        "Mention which source numbers you used.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )


def answer(question):
    hits = retrieve(question)
    prompt = build_prompt(question, hits)
    print("=" * 60)
    print("PROMPT SENT TO THE LLM:")
    print("=" * 60)
    print(prompt)
    print("=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(ask_llm(prompt))
    print("\nSources:", sorted({h["source"] for h in hits}))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why did the Challenger disaster happen?"
    answer(question)