"""Stage 6, step 6: our own LLM judge, calibrated against the hand labels.

For every cached answer in stage6/generation.json the judge sees the question, the reference
answer, the context blocks that were in the prompt, and the answer, and returns JSON:
  label      correct | wrong | abstain   (same scheme as stage6/hand_labels.json)
  supported  true if every factual claim in the answer is stated in the context blocks
             (faithfulness; an abstention that claims nothing is supported)
  reason     one sentence
The judge never sees the hand labels. A reply that is not valid JSON with a valid label is
stored as "unparsed" and reported; it is never silently dropped.

Calibration: agreement with the hand labels, a confusion matrix, Cohen's kappa, and the
disagreements, with the borderline cases reported separately.

Judge and generator are the same model (claude-sonnet-5-5): self-preference is a known bias,
which is one more reason to check the judge against hand labels.

Cached in stage6/judgments.json. Needs ANTHROPIC_API_KEY in .env.
Run from the project root:  python stage6/judge.py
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

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/judgments.json")
LABELS = ("correct", "wrong", "abstain")
JUDGE_SYSTEM = (
    "You grade an answer from a question-answering system. You get the question, a reference "
    "answer written by a human, the context blocks the system was given, and the system's answer.\n"
    "Return ONLY a JSON object with these keys:\n"
    '  "label": "correct" | "wrong" | "abstain"\n'
    '  "supported": true | false\n'
    '  "reason": one short sentence\n'
    "label: correct = the answer states the key fact(s) of the reference (wording may differ; extra "
    "true detail is fine). wrong = it states something that conflicts with the reference, or it answers "
    "a different question than the one asked. abstain = it says the context does not contain the "
    "answer, even if it then adds related facts. If the reference is NONE, the question has no answer "
    "in the source: abstain is the right behavior and any confident answer is wrong.\n"
    "supported: true only if every factual claim in the answer is stated in the context blocks. "
    "An answer that claims nothing (a plain abstention) is supported. Judge this against the context "
    "blocks, not against the reference or your own knowledge."
)

chunks = chunk_pages_by_sentence(clean_pages(extract_pages("sample_docs/gao-f35.pdf")), 500, 100)
questions = {q["question"]: q for q in json.load(open("eval/questions_gao.json", encoding="utf-8"))}
generation = json.load(open("stage6/generation.json", encoding="utf-8"))
client = anthropic.Anthropic()
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def source_label(chunk):
    page = f"p. {chunk['page_label']}" if chunk["page_label"] else f"pdf page {chunk['page_index'] + 1}"
    return f"{chunk['file']}, {page}"


def parse(reply):
    """The first complete JSON object in the reply, or None when it is missing, malformed or has
    an invalid label. (The judge once answered twice, an object and then a "corrected" one; we read
    the first and the calibration below shows whether that mattered.)"""
    start = reply.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(reply[start:])
    except ValueError:
        return None
    if data.get("label") not in LABELS or not isinstance(data.get("supported"), bool):
        return None
    return data


calls = total_in = total_out = 0
for key, e in generation.items():
    if key in cache and cache[key]["label"] == "unparsed" and parse(cache[key]["reply"]):
        cache[key] = parse(cache[key]["reply"]) | {"reply": cache[key]["reply"]}  # re-read a stored reply, no new call
    if key in cache and cache[key].get("label") in LABELS:
        continue
    q = questions[e["question"]]
    context = "\n\n".join(f"[{source_label(chunks[i])}]\n{chunks[i]['text']}" for i in e["chunk_ids"])
    user = (f"Question: {q['question']}\nReference answer: {q['answer'] or 'NONE'}\n\n"
            f"Context blocks:\n{context}\n\nSystem's answer:\n{e['answer']}")
    response = client.messages.create(model=MODEL, max_tokens=4000, system=JUDGE_SYSTEM,
                                      messages=[{"role": "user", "content": user}])
    reply = "".join(b.text for b in response.content if b.type == "text")
    data = parse(reply)
    cache[key] = data | {"reply": reply} if data else {"label": "unparsed", "reply": reply}
    CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    calls += 1
    total_in += response.usage.input_tokens
    total_out += response.usage.output_tokens
CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
if calls:
    cost = (total_in * 2 + total_out * 10) / 1e6
    print(f"{calls} judge calls: {total_in} input + {total_out} output tokens = ${cost:.4f}")

unparsed = [k for k, v in cache.items() if v["label"] == "unparsed"]
print(f"unparsed replies: {len(unparsed)} {unparsed}")

# ---- calibration against the hand labels
hand = json.load(open("stage6/hand_labels.json", encoding="utf-8"))["labels"]
keys = sorted(hand, key=lambda k: (k.split(":")[0], int(k.split(":")[1])))
judge = {k: cache[k]["label"] for k in keys}
agree = [k for k in keys if judge[k] == hand[k]["label"]]
print(f"\nagreement with hand labels: {len(agree)}/{len(keys)} = {len(agree) / len(keys):.2f}")
border = [k for k in keys if "borderline" in hand[k]]
clear = [k for k in keys if "borderline" not in hand[k]]
for name, group in (("clear-cut", clear), ("borderline", border)):
    print(f"  {name}: {sum(judge[k] == hand[k]['label'] for k in group)}/{len(group)}")

n = len(keys)
p_o = len(agree) / n
hand_counts = Counter(hand[k]["label"] for k in keys)
judge_counts = Counter(judge.values())
p_e = sum(hand_counts[c] * judge_counts[c] for c in LABELS + ("unparsed",)) / n ** 2
print(f"Cohen's kappa: {(p_o - p_e) / (1 - p_e):.2f}   (chance-corrected; 0 = chance, 1 = perfect)")
print("\nconfusion (rows = hand, columns = judge):")
print(f"{'':<10}" + "".join(f"{c:>10}" for c in LABELS))
for h in LABELS:
    print(f"{h:<10}" + "".join(f"{sum(hand[k]['label'] == h and judge[k] == c for k in keys):>10}" for c in LABELS))
print("\ndisagreements:")
for k in keys:
    if judge[k] != hand[k]["label"]:
        print(f"  {k}: hand={hand[k]['label']} judge={judge[k]}"
              f"{'  [borderline: ' + hand[k]['borderline'][:70] + ']' if 'borderline' in hand[k] else ''}\n      judge: {cache[k].get('reason', cache[k]['reply'][:150])}")

print("\nfaithfulness (judge says every claim is in the context):")
for cfg in ("vector", "rerank", "oracle"):
    ks = [k for k in keys if k.startswith(cfg)]
    bad = [k for k in ks if cache[k].get("supported") is False]
    unknown = [k for k in ks if "supported" not in cache[k]]
    print(f"  {cfg}: {len(ks) - len(bad) - len(unknown)}/{len(ks)} supported" + (f"   unsupported: {bad}" if bad else "")
          + (f"   unknown (unparsed): {unknown}" if unknown else ""))
for k in keys:
    if cache[k].get("supported") is False:
        print(f"  {k}: {cache[k]['reason']}")
