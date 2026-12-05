#!/usr/bin/env python3
"""check.py reads a page's text from its <main>, scripts and styles removed. A stylesheet that names "<main" in a
comment must not pull its own rules into that text (dotcomjack.com blog, 2026-12-04: "font-weight: 400" was read as
an unscoped 9b count and the probe paged red). Exit 0 when every check passes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import check  # noqa: E402

PAGE = (b"<!doctype html><html><head><style>\n/* the <main> column */\n.pf main a { font-weight: 400; }\n</style>"
        b"</head><body><main><h1>Grux Local</h1><p>The 9B went from 400 to 458 of 464 on a MacBook Pro.</p>"
        b"<script>var w = 'font-weight: 700';</script></main></body></html>")

fails = 0
for name, got in (("text_of", check.text_of(PAGE, "fixture")), ("sentences_of", " ".join(check.sentences_of(PAGE)))):
    ok = "font-weight" not in got and "400 to 458" in got
    print(("PASS " if ok else "FAIL ") + f"{name}: style and script text dropped, page text kept: {got[:120]!r}")
    fails += not ok
sys.exit(1 if fails else 0)
