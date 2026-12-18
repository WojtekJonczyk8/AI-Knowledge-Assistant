"""Tests for stage7/citations.py. Plain asserts, no pytest.

The main test replays every recorded fixture: it feeds the final answer text to the parser in
pieces of different sizes (1 character up to the whole text) and requires the SAME events as the
fixture, no matter where the text was cut. Then come the edge cases written out by hand.

Run from the project root:  .venv/bin/python stage7/test_citations.py
"""
import json
import random
from pathlib import Path

from citations import CitationParser, merge_tokens, token


def run(parser, pieces):
    events = []
    for p in pieces:
        events += parser.feed(p)
    events += parser.finish()
    return merge_tokens(events)


def cut(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def cut_randomly(text, seed):
    rng, pieces, i = random.Random(seed), [], 0
    while i < len(text):
        n = rng.randint(1, 9)
        pieces.append(text[i:i + n])
        i += n
    return pieces


def test_fixtures():
    """Same events as the recorded streams, for every way of cutting the text."""
    checked = 0
    for path in sorted(Path("stage7/fixtures").glob("*.json")):
        fx = json.loads(path.read_text(encoding="utf-8"))
        done = [e for e in fx.get("events", []) if e["event"] == "done"]
        if not done:
            continue
        events = fx["events"]
        sources = next(e for e in events if e["event"] == "sources")["data"]["chunks"]
        labels = {}
        for c in sources:
            labels.setdefault(c["label"], []).append(c["rank"])
        expected = merge_tokens([e for e in events if e["event"] in ("token", "citation")])
        answer = done[0]["data"]["answer"]
        splits = [cut(answer, n) for n in (1, 2, 3, 7, 50, len(answer))] + [cut_randomly(answer, s) for s in range(20)]
        for pieces in splits:
            parser = CitationParser(labels)
            got = run(parser, pieces)
            assert got == expected, f"{path.name}: events differ for pieces of {len(pieces[0])} characters"
            assert parser.invented == done[0]["data"]["invented_labels"], f"{path.name}: invented labels differ"
            checked += 1
    assert checked > 0, "no fixtures with a done event found"
    print(f"ok  fixtures: {checked} replays matched the recorded events")


LABELS = {"a.pdf, p. 1": [1], "a.pdf, p. 2": [2, 3]}


def test_label_split_across_pieces():
    parser = CitationParser(LABELS)
    got = run(parser, ["See [a.p", "df, p", ". 1] ok"])
    assert got == [token("See "), {"event": "citation", "data": {"label": "a.pdf, p. 1", "ranks": [1]}}, token(" ok")]
    print("ok  a label split over three pieces becomes one citation")


def test_label_shared_by_chunks_lists_every_rank():
    got = run(CitationParser(LABELS), ["[a.pdf, p. 2]"])
    assert got == [{"event": "citation", "data": {"label": "a.pdf, p. 2", "ranks": [2, 3]}}]
    print("ok  a label shared by two chunks carries both ranks")


def test_other_brackets_stay_text():
    parser = CitationParser(LABELS)
    got = run(parser, ["Item [1] and [sic] stay."])
    assert got == [token("Item [1] and [sic] stay.")] and parser.invented == []
    print("ok  [1] and [sic] are plain text, not invented citations")


def test_invented_label_is_text_and_remembered():
    parser = CitationParser(LABELS)
    got = run(parser, ["Claim [b.pdf, p. 9]."])
    assert got == [token("Claim [b.pdf, p. 9].")] and parser.invented == ["b.pdf, p. 9"]
    print("ok  a label that names no chunk in the prompt is text, and recorded as invented")


def test_text_is_not_held_back_without_a_bracket():
    parser = CitationParser(LABELS)
    assert parser.feed("plain words ") == [token("plain words ")]
    assert parser.feed("then [a.pdf") == [token("then ")]  # only the "[..." part is held
    print("ok  text before a bracket goes out at once, only the bracket is held")


def test_unclosed_bracket_flushes_at_the_end():
    parser = CitationParser(LABELS)
    got = run(parser, ["The end [a.pdf, p"])
    assert got == [token("The end [a.pdf, p")]
    print("ok  a bracket still open when the stream ends is flushed as text")


def test_unclosed_bracket_does_not_hold_forever():
    parser = CitationParser(LABELS)
    first = parser.feed("[" + "x" * 200)
    assert "".join(e["data"]["text"] for e in first).startswith("[xxx"), "text must be released after MAX_HOLD"
    print("ok  a [ that never closes is released after 120 characters")


def test_nested_open_bracket():
    got = run(CitationParser(LABELS), ["a [b [a.pdf, p. 1]"])
    assert got == [token("a [b "), {"event": "citation", "data": {"label": "a.pdf, p. 1", "ranks": [1]}}]
    print("ok  a stray [ before a real citation is plain text, the citation still works")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
