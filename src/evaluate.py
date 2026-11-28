import time
from retrieve import retrieve
from generate import build_prompt, ask_llm

with open("questions.txt", encoding="utf-8") as f:
    questions = [line.strip() for line in f if line.strip()]

lines = ["# Hybrid RAG results\n"]
for i, question in enumerate(questions, 1):
    print(f"[{i}/{len(questions)}] {question}")
    hits = retrieve(question)
    reply = ask_llm(build_prompt(question, hits))
    lines.append(f"## {i}. {question}\n")
    lines.append("**Retrieved:** " + ", ".join(
        f"{h['source']} (chunk {h['chunk']}, score {h['score']:.2f})" for h in hits
    ) + "\n")
    lines.append(f"**Answer:** {reply}\n")
    time.sleep(8)  # stay under the rate limit

with open("results_hybrid.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Saved results_hybrid.md")