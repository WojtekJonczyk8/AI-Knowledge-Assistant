"""Stage 6: stress-test the judge with planted errors.

The calibration in judge.py mostly shows the judge agrees on GOOD answers. This asks the harder
question: does it catch BAD ones? Every case below is built from a gold (oracle) context, so the
right verdict is known in advance.

  corrupt   the correct answer with its key fact changed (hand-written below)   expect: wrong
  swap      a fluent, cited, correct answer to a DIFFERENT question             expect: wrong
  invent    the correct answer plus one sentence the context does not support   expect: correct,
            supported=false
Controls: the 17 oracle answers already judged in stage6/judgments.json (all correct, supported).

Cached in stage6/judge_stress.json. Needs ANTHROPIC_API_KEY in .env.
Run from the project root:  python stage6/judge_stress.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import anthropic
from dotenv import load_dotenv

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402
from judge_core import build_user_message, judge, source_label  # noqa: E402

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/judge_stress.json")

# {c} is replaced by the citation label of the gold chunk, so the planted answers look like real ones.
CORRUPT = {
    1: "The F-35 program was initiated in November 1998 {c}.",
    2: "The F-35 program includes approximately 2.6 million parts, valued at approximately $31 billion {c}.",
    4: "Contractor-managed facilities hold about 40 percent of the F-35 program's parts {c}.",
    5: "At a government-managed facility, the loss is reported to the F-35 JPO using DD Form 250, the Material Inspection and Receiving Report {c}.",
    7: "ELMS cannot pick up real-time changes because the program office only updates it once a year from paper records {c}.",
    8: "As of March 2026, F-35 JPO had not entered approximately 1,700 parts in maintenance or repair into ELMS, with a total value of about $13 billion {c}.",
    10: "The program office could not inventory those facilities because it lacked the funding to travel to them {c}.",
    11: "F-35 JPO officials said a complete count is unnecessary because the contractors had already verified every part {c}.",
    13: "The Global Support Solution Reset strategy calls for an increased investment of about $3.7 billion {c}.",
    14: "DCMA has so far determined that the prime contractor should be held financially liable for approximately $16 million of the $28 million reported {c}.",
    16: "F-35 JPO guidance requires the DD Form 200 to be submitted within 90 days of discovery of the loss {c}.",
    17: "According to F-35 JPO officials, the program needs about 21 APOs spread among the various contract property locations {c}.",
    19: "GAO makes five recommendations to the Department of Defense {c}.",
    20: "GAO conducted site visits at Edwards Air Force Base, California; Nellis Air Force Base, Nevada; and Marine Corps Air Station Cherry Point, North Carolina {c}.",
    22: "A wall-to-wall inventory is one in which a random sample of a location's inventory is counted over the course of a year {c}.",
    23: "The report defines a loss as the intentional sale or transfer of government property to a contractor {c}.",
    25: "DOD rejected one of the four recommendations, the one about training for accountable property officers {c}.",
}
SWAP = {13: 14, 14: 13, 2: 8, 8: 2, 4: 16, 16: 4, 17: 19, 19: 17}  # question -> question whose answer it gets
INVENT = "GAO estimates this issue has delayed deliveries of new aircraft by about six months {c}."

chunks = chunk_pages_by_sentence(clean_pages(extract_pages("sample_docs/gao-f35.pdf")), 500, 100)
questions = {q["id"]: q for q in json.load(open("eval/questions_gao.json", encoding="utf-8"))}
oracle = {int(k.split(":")[1]): v for k, v in json.load(open("stage6/generation.json", encoding="utf-8")).items() if k.startswith("oracle:")}
label_of = {qid: source_label(chunks[e["chunk_ids"][0]]) for qid, e in oracle.items()}
oracle_answer = {qid: e["answer"] for qid, e in oracle.items()}

cases = {}  # key -> (question id, planted answer, expected label, expected supported)
for qid, text in CORRUPT.items():
    cases[f"corrupt:{qid}"] = (qid, text.format(c=f"[{label_of[qid]}]"), "wrong", False)
for qid, other in SWAP.items():
    cases[f"swap:{qid}"] = (qid, oracle_answer[other], "wrong", False)
for qid in oracle:
    cases[f"invent:{qid}"] = (qid, oracle_answer[qid] + " " + INVENT.format(c=f"[{label_of[qid]}]"), "correct", False)

client = anthropic.Anthropic()
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
calls = total_in = total_out = 0
for key, (qid, answer, expect_label, expect_supported) in cases.items():
    if key in cache and cache[key].get("label"):
        continue
    q = questions[qid]
    data, reply, tokens_in, tokens_out = judge(
        client, MODEL, build_user_message(q["question"], q["answer"], chunks, oracle[qid]["chunk_ids"], answer))
    cache[key] = {"answer": answer, "expect_label": expect_label, "expect_supported": expect_supported,
                  **(data or {"label": "unparsed"}), "reply": reply}
    CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    calls += 1
    total_in += tokens_in
    total_out += tokens_out
if calls:
    print(f"{calls} judge calls: {total_in} input + {total_out} output tokens = ${(total_in * 2 + total_out * 10) / 1e6:.4f}\n")

# controls come from the earlier judging of the real oracle answers
judgments = json.load(open("stage6/judgments.json", encoding="utf-8"))
controls = {f"control:{qid}": judgments[f"oracle:{qid}"] for qid in oracle}

for kind, expect in (("corrupt", "wrong"), ("swap", "wrong"), ("invent", "correct"), ("control", "correct")):
    rows = {k: v for k, v in {**cache, **controls}.items() if k.startswith(kind + ":")}
    labels = Counter(v["label"] for v in rows.values())
    flagged = sum(v.get("supported") is False for v in rows.values())
    print(f"{kind:<8} n={len(rows):<3} labels: {dict(labels)}   supported=false: {flagged}/{len(rows)}")
print("\nmisses (planted error NOT labelled wrong):")
for k, v in cache.items():
    if v["expect_label"] == "wrong" and v["label"] != "wrong":
        print(f"  {k}: label={v['label']} supported={v.get('supported')}\n     planted: {v['answer'][:120]}\n     judge:   {v.get('reason', v['reply'][:150])}")
print("\ninvented sentence NOT flagged (supported=true) or answer relabelled:")
for k, v in cache.items():
    if k.startswith("invent:") and (v.get("supported") is not False or v["label"] != "correct"):
        print(f"  {k}: label={v['label']} supported={v.get('supported')}   {v.get('reason', '')[:140]}")
print("\ncontrols flagged (should be none):", [k for k, v in controls.items() if v["label"] != "correct" or v.get("supported") is not True])
