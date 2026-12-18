"""Stage 7, step 7e: can a score threshold warn the reader that the retrieved evidence is probably wrong?

The UI has a `weak_match` notice ("the best passage scored low, verify against the sources"). It is
`null` in the API until this step shows a rule that works. No API calls, no money: only retrieval.

QUESTION. When the 5 chunks sent to the prompt do NOT contain the answer chunk (a retrieval miss,
which can read like a real answer), is the top cross-encoder score lower than when they do?

DECISION RULE, written BEFORE looking at any number:
  * Data (scoring only, never the GAO test split, which has been used once):
      GAO dev questions (id % 3 != 0) and the NIST questions (a different document).
      Pooled, because each alone has too few misses. Both are also printed separately.
  * Miss = an answerable question whose answer chunk is not in the top 5. Hit = it is.
    Unanswerable questions are printed for information only: the model abstains on those and the
    "Not in your documents" notice already covers them.
  * Signal = the top-1 cross-encoder logit (`score` of rank 1 in hybrid_rerank mode). Nothing else
    is tried, so the result cannot be fished out of many signals.
  * Candidate thresholds T = the midpoints between neighbouring observed top-1 scores.
    weak_match = (top-1 score < T).
  * SHIP a threshold only if the pooled data has at least 3 misses AND some T flags at least 2/3 of
    the misses while flagging at most 10% of the hits. Among the Ts that qualify, take the lowest
    (fewest alarms). Otherwise weak_match stays null and the findings are written up instead.
  * Why the 10% limit: a warning on right answers teaches the reader to ignore it.

Run from the project root:  .venv/bin/python stage7/calibrate_weak_match.py
"""
import json
import re
import sys

sys.path.insert(0, "stage5")
sys.path.insert(0, "stage7")
from retrieval import accepted_sources, is_answer, load_index  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

from index import Index, connect  # noqa: E402

TOP_K, POOL = 5, 30
canon = lambda s: re.sub(r"(?<=[A-Za-z0-9])- (?=[A-Za-z0-9])", "-", s)  # as in verify_index.py

SETS = [  # (label, pdf, questions)
    ("GAO dev", "sample_docs/gao-f35.pdf",
     [q for q in json.load(open("eval/questions_gao.json", encoding="utf-8")) if q["split"] == "dev"]),
    ("NIST", "sample_docs/NIST.CSWP.29.pdf",
     json.load(open("eval/questions_nist.json", encoding="utf-8"))),
]


def collect():
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    rows = []
    for label, pdf, questions in SETS:
        chunks, normalized, _vectors, _bm25, model = load_index(pdf=pdf)
        normalized = [canon(n) for n in normalized]
        index = Index(connect(), model, reranker)
        index.add_document("doc", chunks)
        for q in questions:
            found = index.search(q["question"], mode="hybrid_rerank", top_k=TOP_K, pool=POOL)
            scores = [c["score"] for c in found]
            if q["source"] is None:
                kind = "unanswerable"
            else:
                sources = [canon(s) for s in accepted_sources(q)]
                where = [r for r, c in enumerate(found, 1)
                         if is_answer(normalized[int(c["chunk_id"].split(":")[1])], sources)]
                kind = "hit" if where else "miss"
            rows.append({"set": label, "id": q["id"], "type": q.get("type"), "kind": kind,
                         "top1": round(float(scores[0]), 3), "top2": round(float(scores[1]), 3),
                         "answer_rank": where[0] if kind == "hit" else None})
    return rows


def flagged(rows, t):
    return [r for r in rows if r["top1"] < t]


def evaluate(rows):
    misses = [r for r in rows if r["kind"] == "miss"]
    hits = [r for r in rows if r["kind"] == "hit"]
    tops = sorted({r["top1"] for r in rows if r["kind"] in ("hit", "miss")})
    candidates = [(a + b) / 2 for a, b in zip(tops, tops[1:])]
    table = []
    for t in candidates:
        m = sum(r["top1"] < t for r in misses)
        h = sum(r["top1"] < t for r in hits)
        table.append((t, m, h))
    ok = [(t, m, h) for t, m, h in table if misses and m >= 2 / 3 * len(misses) and h <= 0.10 * len(hits)]
    return misses, hits, table, (min(ok) if ok else None)


if __name__ == "__main__":
    rows = collect()
    json.dump(rows, open("stage7/weak_match_calibration.json", "w"), indent=1)

    print(f"{'set':<9}{'id':>3}  {'kind':<13}{'top1':>7}{'top2':>7}  answer rank  type")
    for r in sorted(rows, key=lambda r: r["top1"]):
        print(f"{r['set']:<9}{r['id']:>3}  {r['kind']:<13}{r['top1']:>7.2f}{r['top2']:>7.2f}  "
              f"{str(r['answer_rank'] or '-'):>11}  {r['type']}")

    for label, subset in [("pooled", rows)] + [(s[0], [r for r in rows if r["set"] == s[0]]) for s in SETS]:
        misses, hits, table, best = evaluate(subset)
        print(f"\n{label}: {len(hits)} hits, {len(misses)} misses, "
              f"{sum(r['kind'] == 'unanswerable' for r in subset)} unanswerable")
        for kind in ("hit", "miss", "unanswerable"):
            xs = sorted(r["top1"] for r in subset if r["kind"] == kind)
            if xs:
                print(f"  top-1 score, {kind:<12} min {xs[0]:6.2f}  median {xs[len(xs) // 2]:6.2f}  max {xs[-1]:6.2f}")
        if label == "pooled":
            print("  threshold  misses flagged  hits flagged")
            for t, m, h in table:
                print(f"  {t:9.2f}  {m:>6}/{len(misses):<8}  {h:>5}/{len(hits)}")
            if len(misses) < 3:
                print("\nRESULT: fewer than 3 misses, a threshold cannot be calibrated. weak_match stays null.")
            elif best:
                t, m, h = best
                print(f"\nRESULT: SHIP weak_match = (top-1 score < {t:.2f}): flags {m}/{len(misses)} misses, {h}/{len(hits)} hits.")
            else:
                print("\nRESULT: no threshold meets the rule. weak_match stays null.")
