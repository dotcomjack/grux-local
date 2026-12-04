#!/usr/bin/env python3
"""Score a file-naming results file against gold.jsonl.

    python3 score.py results/4b-16gb.jsonl
    python3 score.py --self-test

Rules (pre-registered in the design, "Eval" section):
  useful        a text item whose preview says decision "rename" with a proposedName
                that meets every `must` group. A group is met when any one of its
                keywords appears in the name as whole words, case-insensitive, with
                CamelCase and punctuation split ("BoardingPass" and "boarding-pass" meet
                "boarding pass") and the last word allowed to run on ("receipt" meets
                "Receipts"). Never inside another word: "uber" does not meet "October".
  left alone    a no-text item whose preview gives reason "noText" and no proposedName.
  wrong         anything else, including a missing row and an error row (timeout).
  latency       readMs + modelMs over every row that carries both, p50 and p95 by
                nearest rank (the value at position ceil(p/100 * n) in sorted order).

Bar: useful >= 0.90, left alone >= 0.95, p95 <= 3000 ms. Exit 0 when all three hold,
1 when any misses, 2 when the inputs cannot be read.
"""
import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
USEFUL_BAR = 0.90
LEFT_ALONE_BAR = 0.95
P95_BAR_MS = 3000


def words(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s))
    return [w for w in re.split(r"[^a-z0-9]+", s.lower()) if w]


def meets(name_words, keyword):
    """A keyword is met by a run of whole name words: every word equal, except that the
    last may be a prefix ("receipt" meets "Receipts"). Whole words, so "uber" never
    meets "October" and "chase" never meets "Purchase"."""
    kw = words(keyword)
    if not kw:
        return False
    for i in range(len(name_words) - len(kw) + 1):
        run = name_words[i:i + len(kw)]
        if run[:-1] == kw[:-1] and run[-1].startswith(kw[-1]):
            return True
    return False


def unmet_groups(name, must):
    # Both readings of the name: CamelCase split ("Git Hub") and whole ("github").
    # Fixed 2026-10-28 after "GitHub Security Alert" was scored as missing "github".
    split, whole = words(name), [w for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w]
    return [g for g in must if not any(meets(split, w) or meets(whole, w) for w in g)]


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def score(gold, rows):
    """gold: list of gold dicts. rows: list of result dicts (the last row per id wins)."""
    last = {}
    for r in rows:
        last[r["id"]] = r
    text = [g for g in gold if not g["expectLeftAlone"]]
    blank = [g for g in gold if g["expectLeftAlone"]]
    useful, left_alone, wrong = 0, 0, []
    for g in text:
        r = last.get(g["id"])
        if r is None:
            wrong.append((g, None, "no result"))
            continue
        if "error" in r:
            wrong.append((g, r, "error: " + str(r["error"])))
            continue
        name = r.get("proposedName")
        if r.get("decision") != "rename" or not isinstance(name, str) or not name.strip():
            wrong.append((g, r, f"left alone ({r.get('reason')})"))
            continue
        miss = unmet_groups(name, g["must"])
        if miss:
            wrong.append((g, r, "missing " + " and ".join("/".join(m) for m in miss)))
        else:
            useful += 1
    for g in blank:
        r = last.get(g["id"])
        if r is None:
            wrong.append((g, None, "no result"))
        elif "error" in r:
            wrong.append((g, r, "error: " + str(r["error"])))
        elif r.get("reason") == "noText" and not r.get("proposedName"):
            left_alone += 1
        else:
            wrong.append((g, r, f"expected noText, got {r.get('decision')}/{r.get('reason')}"))
    gold_ids = {g["id"] for g in gold}
    lat = [r["readMs"] + r["modelMs"] for i, r in last.items()
           if i in gold_ids and isinstance(r.get("readMs"), (int, float)) and isinstance(r.get("modelMs"), (int, float))]
    rep = {
        "text": len(text), "useful": useful, "useful_rate": useful / len(text) if text else None,
        "blank": len(blank), "left_alone": left_alone, "left_alone_rate": left_alone / len(blank) if blank else None,
        "results": sum(1 for g in gold if g["id"] in last), "gold": len(gold),
        "latency_n": len(lat), "p50": percentile(lat, 50), "p95": percentile(lat, 95), "wrong": wrong,
    }
    rep["checks"] = {
        "useful": rep["useful_rate"] is not None and rep["useful_rate"] >= USEFUL_BAR,
        "left_alone": rep["left_alone_rate"] is not None and rep["left_alone_rate"] >= LEFT_ALONE_BAR,
        "p95": rep["p95"] is not None and rep["p95"] <= P95_BAR_MS,
    }
    rep["pass"] = all(rep["checks"].values())
    return rep


def fmt_rate(n, d, r):
    return f"{n}/{d} = {r:.3f}" if r is not None else f"{n}/{d} = n/a"


def print_report(rep, label):
    print(f"file-naming eval: {label}")
    print(f"  coverage    {rep['results']}/{rep['gold']} items have a result")
    c = rep["checks"]
    print(f"  useful      {fmt_rate(rep['useful'], rep['text'], rep['useful_rate'])}   bar >= {USEFUL_BAR}  {'PASS' if c['useful'] else 'FAIL'}")
    print(f"  left alone  {fmt_rate(rep['left_alone'], rep['blank'], rep['left_alone_rate'])}   bar >= {LEFT_ALONE_BAR}  {'PASS' if c['left_alone'] else 'FAIL'}")
    print(f"  latency     readMs+modelMs over {rep['latency_n']} rows: p50 {rep['p50']} ms, p95 {rep['p95']} ms   "
          f"bar p95 <= {P95_BAR_MS}  {'PASS' if c['p95'] else 'FAIL'}")
    if rep["wrong"]:
        print(f"  wrong ({len(rep['wrong'])}):")
        for g, r, why in rep["wrong"]:
            name = r.get("proposedName") if r else None
            print(f"    {g['id']:28s} {g['category']:18s} proposed {json.dumps(name)}  [{why}]")
    print("VERDICT: " + ("PASS" if rep["pass"] else "FAIL, below the pre-registered bar"))


def self_test():
    gold = [
        {"id": "t1", "category": "tickets", "must": [["delta"], ["boarding pass", "flight"]], "expectLeftAlone": False},
        {"id": "t2", "category": "invoices", "must": [["stripe"], ["invoice", "bill"]], "expectLeftAlone": False},
        {"id": "t3", "category": "code", "must": [["swift"], ["error", "failed"]], "expectLeftAlone": False},
        {"id": "b1", "category": "no-text", "must": [], "expectLeftAlone": True},
        {"id": "b2", "category": "no-text", "must": [], "expectLeftAlone": True},
    ]

    def ren(i, name, ms=(200, 700)):
        return {"id": i, "decision": "rename", "reason": None, "proposedName": name, "readMs": ms[0], "modelMs": ms[1]}

    def leave(i, reason="noText", ms=(150, 0)):
        return {"id": i, "decision": "leave", "reason": reason, "proposedName": None, "readMs": ms[0], "modelMs": ms[1]}

    good = [ren("t1", "Delta BoardingPass Nov 14"), ren("t2", "Stripe Invoice Oct 2026"),
            ren("t3", "Swift Build Error Log"), leave("b1"), leave("b2")]
    cases = [
        ("all good passes", good, True, {}),
        ("a name missing its kind fails useful", [ren("t1", "Delta Nov 14")] + good[1:], False, {"useful": False}),
        ("a text item left alone fails useful", [leave("t1", "humanName")] + good[1:], False, {"useful": False}),
        ("a no-text item renamed fails left alone", good[:3] + [ren("b1", "Sunset Gradient"), good[4]], False, {"left_alone": False}),
        ("a no-text item skipped for another reason fails", good[:3] + [leave("b1", "modelDeclined"), good[4]], False, {"left_alone": False}),
        ("a slow p95 fails latency", good[:4] + [leave("b2", ms=(900, 2500))], False, {"p95": False, "useful": True, "left_alone": True}),
        ("a missing row is wrong", good[1:], False, {"useful": False}),
        ("a timeout row is wrong", [{"id": "t1", "error": "timeout"}] + good[1:], False, {"useful": False}),
        ("the last row per id wins", [ren("t1", "Nothing Useful")] + good, True, {}),
        ("a keyword inside another word does not count", [ren("t1", "Delta Flight"), ren("t2", "Unstriped Billing"),
                                                           ren("t3", "Swiftly Failed")] + good[3:], False, {"useful": False}),
        ("no latency at all fails", [{k: v for k, v in r.items() if k != "modelMs"} for r in good], False, {"p95": False}),
    ]
    bad = 0
    for title, rows, want_pass, want_checks in cases:
        rep = score(gold, rows)
        ok = rep["pass"] == want_pass and all(rep["checks"][k] == v for k, v in want_checks.items())
        print(f"  {'ok  ' if ok else 'FAIL'} {title}: pass={rep['pass']} checks={rep['checks']}")
        bad += not ok
    unit = [("October Ride Receipt", [["uber"]], False), ("Purchase Summary", [["chase"]], False),
            ("Uber Ride Receipts", [["uber"], ["receipt"]], True), ("Wi-Fi Settings", [["wi fi"], ["settings"]], True),
            ("W-9 Tax Form", [["w-9"]], True), ("deltaBoardingPass", [["delta"], ["boarding pass"]], True)]
    for name, must, want in unit:
        got = not unmet_groups(name, must)
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'} {name!r} meets {must}: {got}")
        bad += not ok
    rep = score(gold, good)
    exact = rep["p50"] == 900 and rep["p95"] == 900 and rep["useful"] == 3 and rep["left_alone"] == 2
    print(f"  {'ok  ' if exact else 'FAIL'} exact numbers on the good set: useful {rep['useful']}, left alone {rep['left_alone']}, p50 {rep['p50']}, p95 {rep['p95']}")
    bad += not exact
    total = len(cases) + len(unit) + 1
    print(f"self-test: {total - bad} of {total} passed")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description="Score a file-naming results file against the gold set.")
    ap.add_argument("results", nargs="?", help="results/<label>.jsonl from run.py")
    ap.add_argument("--gold", default=os.path.join(HERE, "gold.jsonl"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.results:
        ap.error("give a results file, or --self-test")
    try:
        gold = [json.loads(l) for l in open(a.gold) if l.strip()]
        rows = [json.loads(l) for l in open(a.results) if l.strip()]
    except (OSError, ValueError) as e:
        print(f"cannot read inputs: {e}")
        return 2
    if not gold:
        print("gold is empty")
        return 2
    rep = score(gold, rows)
    print_report(rep, os.path.basename(a.results))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
