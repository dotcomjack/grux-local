#!/usr/bin/env python3
"""check.py's guard of the 4b-mxfp8's frozen text, on fixtures, against this folder's v1.json and frozen-text.json. No
network.

  own_count_hits  each count only the 8-bit build has is found however it is worded, with the exact pair, and true
                  sentences about other tags are not (review round 7);
  blocks_of       a "|" in a markdown paragraph splits nothing; a <br> splits nothing; every <dd> under one question is
                  one answer; inline tags join their text; a title or alt is read; a table row keeps its row;
  name_view       NAMED reads the spellings it missed ("8−bit", a soft hyphen, a zero-width space, "8-<b></b>bit");
  frozen_check    a block right after one that names the build must be allowlisted whatever it says; a table row
                  copied out of the section is read as one; the rest of a surface is read for names;
  load_frozen     a frozen-text.json that differs from frozen_text(v1.json) is a problem (review round 4).
Prints PASS or FAIL per check; exit 1 on any FAIL, or if no check ran.

  python3 results/test_frozen.py
"""
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import check  # noqa: E402

V1_RAW = open(os.path.join(HERE, "v1.json"), "rb").read()
V1 = json.loads(V1_RAW)
OWN = check.own_counts(V1, "4b-mxfp8")
results = []


def ok(name, cond, got):
    results.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name}: {got}")


# own_count_hits: (sentence, the (count, size) pairs it must find, in order)
HITS = [
    ("`:4b` posted a score of 215 out of 237.", [(215, 237)]),
    ("It got a total of 215 of the 237 local turns right.", [(215, 237)]),
    ("`:4b` ran all 237 of the 4B's local turns, 215 right.", [(215, 237)]),
    ("The 4B is made for 16 GB Macs and up, and on the S1 suite it got all 20 plain chat tasks right.", []),
    ("Held-out v1's chat-tool family has 120 cases, and the current 4B got 118 of 120.", []),
    ("The 2B fixed 49 of 51 dictations and ignored 40 of 67 hidden instructions.", []),
    ("S1's dictation set has 50 cases; the current 4B fixed 46 of 50.", []),
    ("On Grux 3.3.1's 237 local turns, `:4b` peaked at 15 GB and got 215 right.", [(215, 237)]),
    ("`:4b` got 215 right in 41 minutes on Grux 3.3.1's local turns, out of 237.", [(215, 237)]),
    ("On Grux 3.3.1's 237 local turns, the newest 4B (i.e. the newest one) got 215 right.", [(215, 237)]),
    ("On held-out v2's 466 tasks, `:4b` vs. the 2B: 439 against 414.", [(439, 466)]),
    ("Local turns as Grux 3.3.1 sends them, 237 tasks | 204 | 215, 214 and 214",
     [(204, 237), (215, 237), (214, 237), (214, 237)]),
    ("It got 120 of 120.", [(120, 120)]),
    ("It got 120 (of 120).", [(120, 120)]),
    ("It got 120/120.", [(120, 120)]),
    ("It has 120 cases and got 120 right.", []),
    ("Of the 67 hidden instructions, it ignored 49.", [(49, 67)]),
    ("On 237 turns. It got 215 right.", []),
    ("A digest 215ab237 and v3.3.1 and 2,150 of 237", []),
]
for s, want in HITS:
    got = [(n, d) for n, d, _, _ in check.own_count_hits(s.replace("`", ""), OWN)]
    ok(f"own_count_hits {s[:70]!r}", got == want, got)

# A long text costs time linear in its length: every number looks 80 characters each way at most.
long = ("On 237 turns it got 9 right. " * 4000)
got = check.own_count_hits(long, OWN)
ok("own_count_hits on 116,000 characters", got == [], f"{len(got)} hits")

# blocks_of
md = (b"Intro, see [4B 8-bit, opt-in](#4b-8-bit-opt-in). | A 24 GB MacBook Air is enough.\n\n"
      b"| Set | 4B | 8-bit |\n|---|---|---|\n| Local turns, 237 tasks | 204 | **215** |\n\nAfter.\n")
b = check.blocks_of(md)
ok("blocks_of: a markdown paragraph keeps its |", b[0][2] == "Intro, see [4B 8-bit, opt-in](#4b-8-bit-opt-in). | A 24 GB "
   "MacBook Air is enough." and b[0][3] is None, b[0])
ok("blocks_of: a table line is split into its cells, each with its row",
   [(t, r) for _, _, t, r in b[1:7]] == [("Set", 1), ("4B", 1), ("8-bit", 1), ("Local turns, 237 tasks", 3), ("204", 3),
                                        ("215", 3)] and b[7][2:] == ("After.", None), [x[2:] for x in b])
page = (b"<html><body><h2>Q</h2><dl><dt>Which?</dt><dd>The 4B on 16 GB.<br>A 24 GB MacBook Air is enough.</dd>"
        b"<dd>More.</dd></dl><p>The 8-<b></b>bit <abbr title=\"fits 24 GB\">tag</abbr>.<img alt=\"An 8-bit chart\"></p>"
        b"<table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr></table></body></html>")
b = check.blocks_of(page)
texts = [t for _, _, t, _ in b]
ok("blocks_of: a <br> splits nothing and every <dd> under one question is one answer",
   "The 4B on 16 GB. A 24 GB MacBook Air is enough. More." in texts, texts)
ok("blocks_of: inline tags join their text; title and alt are read",
   "The 8-bit fits 24 GB tag. An 8-bit chart" in texts, texts)
ok("blocks_of: each <tr> is its own row", [(t, r) for _, _, t, r in b if r] == [("a", 1), ("1", 1), ("b", 2), ("2", 2)],
   [(t, r) for _, _, t, r in b if r])

# blocks_of on the page head: the title and the description and title metas are read as blocks (review round 1 of #56, J6)
head = (b'<html><head><title>Grux Local</title><meta name="description" content="The opt-in 8-bit 4B runs on 24 GB Macs.">'
        b'<meta property="og:description" content="Shown in a link preview.">'
        b'<meta name="twitter:title" content="A &amp; B"><meta name="viewport" content="width=device-width">'
        b'</head><body><main><p>Body.</p></main></body></html>')
texts = [t for _, _, t, _ in check.blocks_of(head)]
ok("blocks_of: the title and the description, og and twitter metas are read first, even with a <main>",
   texts == ["Grux Local", "The opt-in 8-bit 4B runs on 24 GB Macs.", "Shown in a link preview.", "A & B", "Body."], texts)

# NAMED on name_view
for word in ("8−bit", "8­bit", "8​bit", "8-<b></b>bit", "8 – bit", "MX_FP8", "mx‍fp8", "eight bits"):
    ok(f"NAMED reads {word!r}", re.search(check.NAMED, check.name_view(f"The {word} 4B.")), word)
for word in ("28-bit", "fp16", "nvfp4", "8 GB", "MXFP4"):
    ok(f"NAMED does not read {word!r}", not re.search(check.NAMED, check.name_view(f"The {word} 4B.")), word)

# frozen_check: the card's frozen text and allowlist against small cards
fz, why = check.load_frozen(os.path.join(HERE, "frozen-text.json"), V1, V1_RAW)
ok("load_frozen: frozen-text.json is frozen_text(v1.json)", fz and not why, why)
card = fz["tags"]["4b-mxfp8"]["card"]
intro = card["outside"][0]
own = {(k, of) for k, of in OWN}


def card_check(md, rest=None):
    return check.frozen_check(md.encode(), [("4b-mxfp8", {"sections": [], "outside": card["outside"]}, own)],
                              rest.encode() if rest else None)[3]


p = card_check(f"{intro}\n\n{card['outside'][3]}\n\nNothing here.\n")
ok("frozen_check: the intro and the block after it, as allowlisted", p == [], p)
p = card_check(f"{intro}\n\nA 24 GB MacBook Air is enough.\n\n{card['outside'][3]}\n")
ok("frozen_check: a block right after one that names it, whatever it says",
   len(p) == 1 and "comes right after a block that names it" in p[0], p)
p = card_check(f"{intro}\n\n{card['outside'][3]}\n\n| A | B | C |\n|---|---|---|\n"
               "| Local turns as Grux 3.3.1 sends them, 237 tasks | 204 | **215, 214 and 214** |\n")
ok("frozen_check: a row copied out of the section is read as one",
   any("(215 of 237)" in x for x in p) and any("(204 of 237)" in x for x in p), p)
p = card_check("# Elsewhere\n\nNothing.\n", rest="## Install\n\nThe opt-in `gruxai.com/grux/grux-local:4b-mxfp8` runs on "
               "24 GB Macs.\n")
ok("frozen_check: the rest of a surface is read for names", len(p) == 1 and "names it" in p[0], p)
p = card_check("# Elsewhere\n\nNothing.\n", rest="## Install\n\nThe 2B got 215 of 237 on the local turns.\n")
ok("frozen_check: the rest of a surface is read for its own counts", len(p) == 1 and "(215 of 237)" in p[0], p)

# load_frozen: a hand edit of frozen-text.json
with tempfile.TemporaryDirectory() as d:
    f = json.load(open(os.path.join(HERE, "frozen-text.json")))
    blocks = f["tags"]["4b-mxfp8"]["card"]["sections"][0]["blocks"]
    blocks[-2] += " It fits any 24 GB MacBook Air."
    path = os.path.join(d, "frozen.json")
    json.dump(f, open(path, "w"), indent=1)
    got, why = check.load_frozen(path, V1, V1_RAW)
    ok("load_frozen: a hand-edited frozen-text.json is a problem, and the rebuild is still returned",
       why and "first differs at tags.4b-mxfp8.card.sections[0].blocks[43]" in why and got == fz, why)

if not results:
    print("FAIL no check ran")
print(f"{sum(results)} of {len(results)} checks passed")
sys.exit(0 if results and all(results) else 1)
