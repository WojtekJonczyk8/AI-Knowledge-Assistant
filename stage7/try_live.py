"""Stage 7, step 7a-3: ask real questions end to end and watch the events arrive.

Builds the GAO report into an in-memory Qdrant index with the real models, then runs
answer_stream with Claude for each question and prints every event as it comes. It also compares
the retrieved chunks with the ones stage 6 stored for the same question (the retrieval should be
identical; the answer wording will differ a little, since the model is not deterministic).

Costs real money: about $0.003 per question (roughly 940 input and 150 output tokens at
$2 / $10 per million). Needs ANTHROPIC_API_KEY in .env. Dev questions only: the test split of the
GAO set has been used once and stays untouched (see CLAUDE.md).

Run from the project root:
  .venv/bin/python stage7/try_live.py                 # dev questions 8, 11, 28
  .venv/bin/python stage7/try_live.py --ids 5 --mode hybrid
"""
import argparse
import json
import sys

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

sys.path.insert(0, "stage5")
from retrieval import load_index  # noqa: E402

from answer import AnthropicLLM, answer_stream  # noqa: E402
from index import Index, connect  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--ids", nargs="+", type=int, default=[8, 11, 28],
                    help="dev question ids (8: normal answer, 11: answer chunk is missed, 28: no answer in the report)")
parser.add_argument("--mode", default="hybrid_rerank", choices=["vector", "hybrid", "hybrid_rerank"])
args = parser.parse_args()

questions = {q["id"]: q for q in json.load(open("eval/questions_gao.json", encoding="utf-8"))}
for qid in args.ids:
    if questions[qid]["split"] != "dev":
        sys.exit(f"Q{qid} is in the test split. It stays untouched (CLAUDE.md): pick a dev question.")

load_dotenv(".env")
chunks, _, _, _, model = load_index(pdf="sample_docs/gao-f35.pdf")
index = Index(connect(), model, CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2"))
index.add_document("gao", chunks)
stage6 = json.load(open("stage6/generation.json", encoding="utf-8"))
llm = AnthropicLLM()
print(f"{len(chunks)} chunks indexed. Mode: {args.mode}\n")

total_in = total_out = 0
for qid in args.ids:
    q = questions[qid]
    print(f"=== Q{qid} ({q['type']}): {q['question']}")
    shown = []
    for e in answer_stream(index, llm, q["question"], mode=args.mode):
        name, d = e["event"], e["data"]
        if name == "status":
            print(f"[status] {d['stage']}")
        elif name == "sources":
            shown = [int(c["chunk_id"].split(":")[1]) for c in d["chunks"]]
            print(f"[sources] retrieval {d['timings_ms']['retrieval']} ms")
            for c in d["chunks"]:
                print(f"   {c['rank']}. {c['label']:<26} score {c['score']:>8}  {c['text'][:60]!r}")
        elif name == "token":
            print(d["text"], end="", flush=True)
        elif name == "citation":
            print(f"<{d['label']} -> rank {d['ranks']}>", end="", flush=True)
        elif name == "done":
            print(f"\n[done] cited ranks {d['cited_ranks']}, abstained {d['abstained']}, stop {d['stop_reason']}, "
                  f"invented {d['invented_labels'] or 'none'}, generation {d['timings_ms']['generation']} ms")
            total_in += d["usage"]["input_tokens"]
            total_out += d["usage"]["output_tokens"]
            print(f"       tokens in {d['usage']['input_tokens']}, out {d['usage']['output_tokens']}")
        elif name == "error":
            print(f"\n[error] {d['code']}: {d['message']}")
    ref = stage6.get(f"rerank:{qid}", {}).get("chunk_ids")
    if args.mode == "hybrid_rerank" and ref is not None:
        print(f"[check] same chunks as stage 6 rerank: {shown == ref}  (stage 6: {ref}, now: {shown})")
    print()

cost = (total_in * 2 + total_out * 10) / 1e6
print(f"total: {total_in} input + {total_out} output tokens = ${cost:.4f}")
