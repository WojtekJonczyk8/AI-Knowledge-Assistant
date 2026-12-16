"""Stage 5, step 9: rewrite the questions with Claude, before retrieval.

Two kinds of rewrite, both generic (the prompts say nothing about NIST or the corpus, as a
general document platform would not know it):
  rewrite  a search query in the formal vocabulary a technical document would use;
           identifiers such as GV.OC-01 stay exactly as written
  hyde     "hypothetical document embedding": a short passage that answers the question, as it
           might appear in the document. An answer-shaped text can sit closer to the real answer
           chunk than the question does. (Claude has not seen the document: it answers from
           general knowledge, so the passage can be wrong. We only use it as a search key.)

Results are cached in stage5/rewrites.json, so reruns cost nothing and the evaluation uses the
same rewrites every time. Delete the file (or one entry) to regenerate. Needs ANTHROPIC_API_KEY
in .env; 9 questions x 2 calls, a few cents at most.

Run from the project root:  python stage5/rewrite_queries.py
"""
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from retrieval import answerable_questions

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage5/rewrites.json")

PROMPTS = {
    "rewrite": (
        "You help a search engine over long technical documents. Rewrite the user's question as one "
        "search query. Replace everyday wording with the formal terms a technical document would "
        "likely use, add close synonyms for the key concepts, and expand abbreviations. Keep any "
        "identifiers, codes or proper names exactly as written. Output only the query, one line."
    ),
    "hyde": (
        "You help a search engine over long technical documents. Write a short passage (2 to 3 "
        "sentences) in the style of the document itself that would directly answer the user's "
        "question. Output only the passage."
    ),
}

client = anthropic.Anthropic()
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

for q in answerable_questions():
    entry = cache.setdefault(str(q["id"]), {"question": q["question"]})
    for kind, system in PROMPTS.items():
        if kind in entry:
            continue
        response = client.messages.create(
            model=MODEL,
            max_tokens=4000,  # room for the model's own thinking plus a short output
            system=system,
            messages=[{"role": "user", "content": q["question"]}],
        )
        if response.stop_reason == "refusal":
            entry[kind] = q["question"]  # fall back to the original question
            continue
        entry[kind] = " ".join("".join(b.text for b in response.content if b.type == "text").split())

CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

for qid, entry in cache.items():
    print(f"\nQ{qid}: {entry['question']}")
    print(f"  rewrite: {entry['rewrite']}")
    print(f"  hyde:    {entry['hyde']}")
