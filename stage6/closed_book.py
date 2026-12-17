"""Stage 6, step 4b: closed-book baseline. Ask Claude the questions with NO document.

Why: if Claude can answer without the report, the benchmark is contaminated or guessable and a
good RAG score proves little. The closed-book score is also the baseline for the "RAG lift".

Each answer is graded by a second Claude call against the reference answer:
  correct  matches the reference
  wrong    states something different (a bluff)
  abstain  says it does not know
For negative questions (no answer in the report) abstaining is the right behavior.

Cached in stage6/closed_book.json. Needs ANTHROPIC_API_KEY in .env.
Run from the project root:  python stage6/closed_book.py [--split dev|test]
"""
import argparse
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/closed_book.json")
ANSWER_SYSTEM = "Answer the question in one or two sentences. If you do not know, say exactly: I don't know."
JUDGE_SYSTEM = (
    "You grade an answer against a reference. Reply with one word on the first line: correct, wrong or "
    "abstain. correct = the answer gives the same key fact(s) as the reference (wording may differ). "
    "wrong = it states something different or adds a different figure. abstain = it says it does not "
    "know. If the reference is NONE, the question has no answer in the source: abstain is the right "
    "behavior, and any confident answer is wrong. Second line: a short reason."
)

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "test"], default="dev")
args = parser.parse_args()

client = anthropic.Anthropic()


def ask(system, user):
    response = client.messages.create(model=MODEL, max_tokens=4000, system=system,
                                      messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in response.content if b.type == "text").strip()


cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
questions = [q for q in json.load(open("eval/questions_gao.json", encoding="utf-8")) if q["split"] == args.split]
for q in questions:
    entry = cache.setdefault(str(q["id"]), {"question": q["question"], "reference": q["answer"], "type": q["type"]})
    if "answer" not in entry:
        entry["answer"] = ask(ANSWER_SYSTEM, q["question"])
    if "grade" not in entry:
        verdict = ask(JUDGE_SYSTEM, f"Question: {q['question']}\nReference: {q['answer'] or 'NONE'}\nAnswer: {entry['answer']}")
        # the grade is the first line that is exactly one label word (the judge sometimes reasons
        # first); a reply with no such line gets "unparsed" and is re-run
        lines = [ln.strip().strip(".*").lower() for ln in verdict.split("\n")]
        entry["grade"] = next((ln for ln in lines if ln in ("correct", "wrong", "abstain")), "unparsed")
        entry["reason"] = verdict
    CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

rows = [cache[str(q["id"])] | {"id": q["id"]} for q in questions]
for r in rows:
    print(f"\nQ{r['id']} [{r['type']}] {r['question']}\n  reference: {r['reference']}\n  closed-book: {r['answer']}\n  -> {r['grade']}: {r['reason'].strip()}")
answerable = [r for r in rows if r["reference"]]
negative = [r for r in rows if not r["reference"]]
print(f"\nanswerable: {len(answerable)}  " + "  ".join(f"{g}={sum(r['grade'] == g for r in answerable)}" for g in ("correct", "wrong", "abstain")))
print(f"negative:   {len(negative)}  " + "  ".join(f"{g}={sum(r['grade'] == g for r in negative)}" for g in ("abstain", "wrong", "correct")))
