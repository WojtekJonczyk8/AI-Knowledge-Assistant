"""Stage 6: cross-check our judge with Ragas on the 20 rerank answers.

Runs in a SEPARATE throwaway venv (not the project venv; see ragas_export.py for why). Reads
stage6/ragas_input.json only. Metrics (ragas.metrics.collections, Ragas 0.4.4), all graded by Claude:
  Faithfulness       claims in the answer supported by the retrieved context      (ours: `supported`)
  FactualCorrectness claims in the answer vs. claims in the reference, F1         (ours: `label`)
  ContextRecall      reference claims attributable to the retrieved context       (ours: hit@5)
The negative questions have no reference answer, so only Faithfulness is computed for them.

Cached in stage6/ragas_results.json; token usage is counted by wrapping the Anthropic client.
Run from the project root with the venv's python:
  <ragas-venv>/bin/python stage6/ragas_check.py [--ids 5 11]
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry

import anthropic  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness  # noqa: E402

load_dotenv()
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/ragas_results.json")
parser = argparse.ArgumentParser()
parser.add_argument("--ids", nargs="*", type=int)
parser.add_argument("--metrics", nargs="+", choices=["faithfulness", "factual_correctness", "context_recall"],
                    default=["faithfulness", "context_recall"],
                    help="factual_correctness is left out by default: it costs about half the calls and penalises extra true detail")
args = parser.parse_args()

client = anthropic.AsyncAnthropic()
usage = {"calls": 0, "input": 0, "output": 0}
_create = client.messages.create


async def counted_create(*a, **kw):
    response = await _create(*a, **kw)
    usage["calls"] += 1
    usage["input"] += response.usage.input_tokens
    usage["output"] += response.usage.output_tokens
    return response


client.messages.create = counted_create
# Ragas defaults to max_tokens=1024; Claude's thinking counts toward it and structured replies got cut off
llm = llm_factory(MODEL, provider="anthropic", client=client, max_tokens=8000)
faithfulness, correctness, recall = Faithfulness(llm=llm), FactualCorrectness(llm=llm), ContextRecall(llm=llm)

rows = json.load(open("stage6/ragas_input.json", encoding="utf-8"))
if args.ids:
    rows = [r for r in rows if r["id"] in args.ids]
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


async def score(row):
    out = {}
    if "faithfulness" in args.metrics:
        out["faithfulness"] = (await faithfulness.ascore(user_input=row["question"], response=row["answer"],
                                                          retrieved_contexts=row["retrieved_contexts"])).value
    if row["reference"] and "factual_correctness" in args.metrics:
        out["factual_correctness"] = (await correctness.ascore(response=row["answer"], reference=row["reference"])).value
    if row["reference"] and "context_recall" in args.metrics:
        out["context_recall"] = (await recall.ascore(user_input=row["question"], retrieved_contexts=row["retrieved_contexts"],
                                                     reference=row["reference"])).value
    return out


async def main():
    try:
        for row in rows:
            if row["key"] in cache:
                continue
            cache[row["key"]] = await score(row)
            CACHE.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
            print(row["key"], cache[row["key"]], flush=True)
    finally:  # report the spend even when a call fails
        cost = (usage["input"] * 2 + usage["output"] * 10) / 1e6
        print(f"\n{usage['calls']} Claude calls, {usage['input']} input + {usage['output']} output tokens = ${cost:.4f}")


asyncio.run(main())
