"""Stage 6: rewrite the GAO questions with Claude (same prompts as stage 5, so results compare).

  rewrite  a search query in the formal vocabulary a technical document would use
  hyde     a short hypothetical passage that answers the question (used only as a search key)

The prompts say nothing about the corpus. The GAO report is dated after the model's training
data, so unlike the NIST CSF the model cannot answer from memory of the document.

Cached in stage6/rewrites_gao.json (reruns are free). Only the requested split is rewritten:
the test split is generated only when we are ready to use it.
Needs ANTHROPIC_API_KEY in .env.

Run from the project root:  python stage6/rewrite_queries.py [--split dev|test]
"""
import argparse
import json
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, "stage5")
from retrieval import answerable_questions  # noqa: E402

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/rewrites_gao.json")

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

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "test"], default="dev")
args = parser.parse_args()

client = anthropic.Anthropic()
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

for q in answerable_questions("eval/questions_gao.json", args.split):
    entry = cache.setdefault(str(q["id"]), {"question": q["question"]})
    for kind, system in PROMPTS.items():
        if kind in entry:
            continue
        response = client.messages.create(model=MODEL, max_tokens=4000, system=system,
                                          messages=[{"role": "user", "content": q["question"]}])
        if response.stop_reason == "refusal":
            entry[kind] = q["question"]
            continue
        entry[kind] = " ".join("".join(b.text for b in response.content if b.type == "text").split())
    CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

for qid, entry in cache.items():
    print(f"\nQ{qid}: {entry['question']}\n  rewrite: {entry['rewrite']}\n  hyde:    {entry['hyde']}")
