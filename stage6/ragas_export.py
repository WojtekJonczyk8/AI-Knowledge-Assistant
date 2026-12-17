"""Stage 6: export the rerank answers as plain JSON for the Ragas cross-check.

Ragas cannot be installed in the project venv (it would pull huggingface-hub 2.x and break the
pinned transformers), so it runs in a separate throwaway venv. That venv needs none of our code,
only this file: question, reference, answer and the text of the chunks that were in the prompt.

Run from the project root:  python stage6/ragas_export.py
"""
import json
import sys

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

chunks = chunk_pages_by_sentence(clean_pages(extract_pages("sample_docs/gao-f35.pdf")), 500, 100)
questions = {q["id"]: q for q in json.load(open("eval/questions_gao.json", encoding="utf-8"))}
generation = json.load(open("stage6/generation.json", encoding="utf-8"))
rows = []
for key, e in generation.items():
    if not key.startswith("rerank:"):
        continue
    qid = int(key.split(":")[1])
    rows.append({"key": key, "id": qid, "question": e["question"], "reference": questions[qid]["answer"] or "",
                 "answer": e["answer"], "retrieved_contexts": [chunks[i]["text"] for i in e["chunk_ids"]]})
json.dump(rows, open("stage6/ragas_input.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(len(rows), "rows written to stage6/ragas_input.json")
