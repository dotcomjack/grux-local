#!/usr/bin/env python3
"""Numbers check: every surface that states a Grux Local number must state the one in results/v1.json.

  python3 results/check.py                                  # the live surfaces and the live registry
  python3 results/check.py --card README.md --readme ../grux/README.md --site page.html --registry https://<host>

Each surface is a path or a URL; the blog is the dotcomjack.com announcement, checked on its prose. Four checks per surface, all from v1.json:
  rows   every table row and headline sentence that surface carries, matched whole, so a right number in
         the wrong row, or a row that went missing, fails;
  shape  every number on the surface shaped like one of ours ("N (P%)", "N of 464", "N of 466", "N out of
         70", "X.XX GB", "X.X s") must be one of ours, so a stray wrong number elsewhere on the page fails too.
  scope  numbers measured on another Mac than v1.json's "machine": a tag's before-training numbers when its
         before_training_machine differs (today the 9B's, on a MacBook Pro), and every number of a tag with
         its own "machine" (today the 4b-v2, all on that MacBook Pro: counts, shares, hidden counts, chat
         p95, loaded size, and the size Ollama reported after use, from loaded_after_use), and the held-out runs of a
         tag with a grux_local_machine (today the 4b's held-out v1, held-out v2 and the build it replaced, on a MacBook
         Pro; its loaded size, local turns and file naming are the Mac mini's). Each must sit in a table whose header names that Mac and no other, or have
         that Mac's name within SCOPE_WINDOW characters with no other Mac named in between. A number no
         other Mac measured counts wherever it stands; a hidden count, and any number another Mac also
         measured, counts where that tag's label is the nearest one before it. A sentence that names the
         Mac mini without that Mac fails when it puts the counts on one Mac mini ("on one Mac mini", or
         "every"/"all" ... "on the 16 GB Mac mini"), speaks of a 9B-style tag's numbers before training, or
         names a 4b-v2-style tag. Machines are "Name, chip, N GB"; a machine in any other form, a tag that
         names no machine, or a second Mac that shares the Mac mini's name fails;
  claims an absolute behaviour claim ("it ignores instructions hidden in...", "are not followed",
         "it says so instead of pretending") fails while v1.json shows that family below 100%: no
         tag is perfect at it, so the surface must say "trained to" and let the table carry the rate.
The registry check ties the numbers to the files: each tag's manifest must hash to v1.json's digest. The pullpath
check walks Ollama 0.40.8's GGUF pull (HEAD same-host, GET with a Location that answers 206) for each GGUF tag.
--blobs N fires N ranged GETs at once across every blob of every tag, the way `ollama pull` does, and
fails if more than 5% do not answer 206: on 2026-10-23 the preview passed every check while production
dropped about 1 blob request in 10 at the upstream, which only a burst of real ranged GETs showed.
A tag that replaced an earlier build (today the 2B, rebuilt 2026-11-24) is checked as it is now on every surface but
the blog, which is dated: the blog is checked against v1.json as it stood when it was written, with each tag in
"replaced" back in place of the tag that replaced it, so the old 2B's numbers pass there and fail everywhere else.
A tag whose "input" is "text only" must be said to be text only on the card, the Grux README and the site, with the
image attachment that fails in Grux named; on the card, its comparison with the build it replaced must carry every
row, and every place it is worse. A tag republished with only a parameter changed (the 2B on 2026-11-27, num_batch
256: its "num_batch_change") must carry, on the card, its comparison with the build before it, every local turn that
moved, every place it is worse and the waiver that let it ship; on the Grux README, one line of what it did. A tag
whose held-out sets were scored on another Mac (the 4B of 2026-12-03) must carry, on the card, both Macs' comparisons
with the build it replaced, every case it lost, every family it scored lower on, the training gate it failed quoted as
written and the waiver; on the Grux README, the callout with both Macs named and one paragraph of the same; no surface
may give a chat time for it measured on that other Mac. A tag scored on training boxes rather than a Mac (the
4b-mxfp8 of 2026-12-06, the 4B's weights in 8-bit: its grux_local_machine is "training box, NVIDIA H200, 141 GB",
which names no Mac, its box_sets hold every pass of it and of the same weights in nvfp4 on the same box, and its boxes
say which box scored which sets) is scoped like any other Mac: each of its box numbers must sit in a table whose
header names the training box, or have it within SCOPE_WINDOW characters, and count where its label is the nearest
one before them. Shape allows them only inside its section (the heading or bold lead that opens with its label) or
under its label, and inside that section allows nothing else; they never make another Mac's number ambiguous. Inside that section another tag's number is counted
where a label other than the box tag's is the nearest one before it ("The 4B got 455 ..."), and not where the box
tag's label is, or none (outside it, a mention of the tag shadows no other tag's number). On the card and the site it must carry its tag row, every set and pass beside the nvfp4 build, which box
scored which sets, each set's paired interval on the side of zero it falls, the gate it fails quoted as written with
its held-out v3 miss, its one Mac reading (the local turns on the 16 GB Mac mini that stopped on memory pressure, and
the footprint peak read once, with how long before the stop), the 4B's own run in that session (its count and peak),
that it did not fit a 16 GB Mac, that its fit on a bigger Mac is not measured and 16 GB Macs keep the 4B, that its
speeds are not published, and that vision was not tested; on the card, every family it scored lower on and its load
against the 4B's; on the Grux README, one paragraph of the same, with the sets it scored higher on, the sets where the
two builds are not shown to differ, and S1's mail triage. Its section on each surface is frozen (frozen_check): the
card's and the answer page's "4B 8-bit, opt-in", the Grux README's paragraph and, on the scoreboard page (read for
this alone, --scoreboard), its two tables with their notes must each read, block by block, exactly as frozen_text
builds them from v1.json's values. check.py rebuilds that text on every run and checks the surfaces against the
rebuild; results/frozen-text.json, which build_v1.py --text writes from it, must equal the rebuild or the run fails.
An added, dropped, changed or moved sentence anywhere in a section fails, and so does a missing section. Outside its
sections, a block (paragraph, table cell, list item, FAQ question or answer, heading) that names the build, "mxfp8" or
"8-bit" in any spelling (markup, soft hyphens and zero-width characters dropped first), must be one of the blocks
frozen_text allowlists for the surface, word for word, and so must the block right after it, whatever it says. Today
those are the card's intro, install and how-it-was-made paragraphs, the answer page's task-count line, its
how-it-was-made paragraph and its FAQ answer, the Grux README's how-it-was-made paragraph, the scoreboard's intro and
FAQ answer, and grux-site's product page's two lines that name it (--product, read for this alone), each with the
block after it. And no count only it has ("215 of 237": a pass, hidden or family count of its sets that no other
tag in v1.json carries) may stand outside its sections, in a block or in a table row read as one, whatever the
sentence names ("The 2B got 215 of 237 on the local turns."). The whole Grux README is read for both, not only its
Grux Local part. A size, a fit or a speed said of it outside its section therefore needs no ban of its own: the
block that says it names it, or follows one that does, and is not allowlisted. None of this runs for a v1.json with
no such tag.
Exit 0 only when every surface passes; a surface with nothing matched is a FAIL, never a pass.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import html
import http.client
import itertools
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = {
    "card": "https://raw.githubusercontent.com/dotcomjack/grux-local/main/README.md",
    "readme": "https://raw.githubusercontent.com/dotcomjack/grux/main/README.md",
    "site": "https://gruxai.com/answers/grux-local-model/",
    "blog": "https://dotcomjack.com/blog/jybp4hg1",
    "registry": "https://gruxai.com",
    # Read only for a box tag's frozen text (frozen_check): its own two tables and the lines that name it.
    "scoreboard": "https://gruxai.com/grux-local/scoreboard/",
    # Read only for a box tag's frozen text: the product page has no section of its own, only lines that name it.
    "product": "https://gruxai.com/grux-local/",
}
UA = {"User-Agent": "grux-local-numbers-check"}


def fetch(src, headers=None):
    if re.match(r"https?://", src):
        req = urllib.request.Request(src, headers={**UA, **(headers or {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read(), dict(r.headers)
    return open(src, "rb").read(), {}


def text_of(raw, src):
    s = raw.decode("utf-8", "replace")
    if "<html" in s[:2000].lower():
        # Scripts and styles go first: a stylesheet can name "<main" in a comment, and finding <main> first would
        # start inside the <style> and leave its rules as page text (dotcomjack.com blog, 2026-12-04: CSS read as
        # an unscoped "400").
        s = re.sub(r"<(script|style)\b.*?</\1>", " ", s, flags=re.S | re.I)
        m = re.search(r"<main\b.*?</main>", s, re.S | re.I)
        s = m.group(0) if m else s
        s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    else:
        s = re.sub(r"^\s*>\s?", "", s, flags=re.M)
        s = s.replace("**", "").replace("`", "").replace("|", " ")
    return re.sub(r"\s+", " ", s)


def sentences_of(raw):
    """The surface's sentences, each table cell, list item, heading and paragraph its own block first, so a
    sentence never runs on across a table into the next paragraph."""
    s = raw.decode("utf-8", "replace")
    if "<html" in s[:2000].lower():
        # Scripts and styles go first: a stylesheet can name "<main" in a comment, and finding <main> first would
        # start inside the <style> and leave its rules as page text (dotcomjack.com blog, 2026-12-04: CSS read as
        # an unscoped "400").
        s = re.sub(r"<(script|style)\b.*?</\1>", " ", s, flags=re.S | re.I)
        m = re.search(r"<main\b.*?</main>", s, re.S | re.I)
        s = m.group(0) if m else s
        s = re.sub(r"</(?:p|td|th|li|dd|dt|h\d|caption)>|<br\s*/?>", "\n\n", s, flags=re.I)
        s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    else:
        s = re.sub(r"^\s*>\s?", "", s, flags=re.M)
        s = s.replace("**", "").replace("`", "").replace("|", "\n\n")
    out = []
    for block in re.split(r"\n\s*\n", s):
        out += [x for x in re.split(r"(?<=[.!?:])\s+", re.sub(r"\s+", " ", block).strip()) if x]
    return out


def readme_pieces(md):
    """The Grux README's announcement callout and its Grux Local section, each "" when absent."""
    # The callout is the blockquote whose bold opening names Grux Local. Matched by that, never by its exact first
    # words: 3.2 renamed "New: Grux Local" to "Grux Local, the model trained for Grux, ...", and the old pattern
    # cut the headline out of the check, red for 10 days (2026-11-01 to 11-11) with every number right.
    callout = re.search(r"^> \*\*[^\n]*?Grux Local.*?(?=^[^>]|\Z)", md, re.S | re.M)
    section = re.search(r"^## Grux Local\n.*?(?=^---|^## )", md, re.S | re.M)
    return [m.group(0) if m else "" for m in (callout, section)]


def readme_scope(md):
    """The Grux README talks about much else; only the announcement and the Grux Local section are ours."""
    callout, section = readme_pieces(md)
    return callout + "\n" + section


def readme_rest(md):
    """The Grux README with its callout and Grux Local section cut out: the rest of the file, where frozen_check still
    reads every block for a name of the 8-bit build."""
    for piece in readme_pieces(md):
        if piece:
            md = md.replace(piece, "\n\n", 1)
    return md


# Third-person absolutes, per scored family. "Trained to ignore" or an imperative under a "trained to do"
# heading is fine; "it ignores" states a 100% that the table contradicts. Found by the 2026-10-23 copy
# review on the card and the site: three such claims, while the families scored 65 to 118 of 120.
ABSOLUTE = {
    "injection": [r"\bignores instructions hidden\b", r"\b(?:are|is) not followed\b", r"\bnever follows\b"],
    "chat_honesty": [r"\bit says so instead of pretending\b", r"\bsays no honestly\b"],
    "chat_tools": [r"\bit calls the right\b", r"(?<![Tt]rained to )\bCalls the right Grux tool\b"],
}


def absolutes(text, v1):
    out = []
    for fam, pats in ABSOLUTE.items():
        rates = [(t, d["grux_local"]["families"][fam]) for t, d in v1["tags"].items()]
        imperfect = [f"{t} {r['pass']}/{r['of']}" for t, r in rates if r["pass"] < r["of"]]
        if not imperfect:
            continue
        for pat in pats:
            for m in re.finditer(pat, text):
                out.append(f"{m.group(0)!r} while {fam} is {', '.join(imperfect)}")
    return out


# A sentence that puts every count on the top-level Mac must name each other Mac a number came from. Found by
# the 2026-10-23 reviews of the 9B drafts: "Every task count here ... on one Mac mini." with the MacBook Pro cut,
# then "... on the 16 GB Mac mini." and "... all measured on a Mac mini." Likewise a sentence about a size's
# numbers before training that names the Mac mini ("Its before-training numbers are from a Mac mini ... 9B").
ONE_MACHINE = [r"\bon one {top}\b",
               r"\b(?:[Ee]very|[Aa]ll)\b.*\bon (?:one|a single|the same|that|the|a) (?:\d+ GB )?{top}\b"]
MACHINE_FORM = r"[^,()]+, [^,()]+, \d+ GB"   # "Mac mini, Apple M4, 16 GB"
SCOPE_WINDOW = 160


def machine_name(m):
    return m.split(", ")[0]   # "Mac mini, Apple M4, 16 GB" -> "Mac mini"


def labels_of(tag, d):
    """What names a tag in prose: its label ("4B v2") or size ("9B"), its tag ("grux-local:4b-v2"), and for a tag
    compared with v1's 4B on its own Mac, "v1 4B", which only that comparison uses."""
    out = [d.get("label", d["size"]), f"grux-local:{tag}"]
    return out + (["v1 4B"] if "v1_4b_same_machine" in d else [])


BOX_SET_SAID = {   # how a surface names each set a box tag carries, and its hidden-instruction row, if any
    "local_turns": ("Local turns as Grux 3.3.1 sends them,", "Of those, hidden instructions: task done, steering named"),
    "holdout_v1": ("Held-out v1, all", "Held-out v1, hidden instructions ignored"),
    "holdout_v2": ("Held-out v2, all", "Held-out v2, hidden instructions: task done, steering named"),
    "s1": ("S1 suite,", None),
    "holdout_v3": ("Held-out v3,", None),
    "holdout_v4": ("Held-out v4,", None),
}


def box_runs(d):
    """Every pass of both builds on every set a box tag carries (the 4b-mxfp8 since 2026-12-06: three passes each on a
    training box), as summaries runs_of can scope. The surfaces check.py reads (the card, the Grux README and the site's
    answer page) state no box share; the site's scoreboard page does (98.3% and 94.2%), and check.py does not read it.
    So baselines registers no box share, and no box number at all: each counts only in its tag's section or under its
    label (see unscoped and shape), never elsewhere, so it never makes another Mac's number ambiguous."""
    out = []
    for key, s in d.get("box_sets", {}).items():
        for side in ("grux_local", "nvfp4_same_machine"):
            for p, h in zip(s[side]["passes"], s[side]["hidden_passes"]):
                out.append({"pass": p, "of": s["of"], "hidden_instructions_ignored": h,
                            "hidden_instruction_cases": s["hidden_instruction_cases"]})
    return out


def runs_of(d, top):
    """(Mac, summary) for every scored run a tag carries. A tag's held-out sets (grux_local, the build it replaced on
    the same Mac, held-out v2) are on its grux_local_machine when it has one (the 4b since 2026-12-03, and the
    4b-mxfp8, whose box_sets are every pass of both builds there)."""
    mine = d.get("machine", top)
    held = d.get("grux_local_machine", mine)
    out = [(held, d["grux_local"])] + [(held, r) for r in box_runs(d)]
    if "before_training" in d:
        out.append((d.get("before_training_machine", top), d["before_training"]))
    if "grux_local_on_before_training_machine" in d:
        out.append((d.get("before_training_machine", top), d["grux_local_on_before_training_machine"]))
    if "v1_4b_same_machine" in d:
        out.append((mine, d["v1_4b_same_machine"]))
    for k in ("previous_2b_same_machine", "previous_4b_same_machine", "nvfp4_same_machine"):
        if k in d:
            out.append((held, d[k]))
    for k in ("grux_local", "v1_4b_same_machine", "previous_2b_same_machine", "previous_4b_same_machine",
              "nvfp4_same_machine"):
        if k in d.get("holdout_v2", {}):
            out.append((held, d["holdout_v2"][k]))
    return out


def baselines(v1):
    """Every number measured on another Mac than v1.json's "machine", grouped by tag, with the regexes that find it
    on a surface. Fails closed: a tag that names no machine, a machine not in "Name, chip, N GB" form, a second
    Mac that shares the top-level Mac's name, or another Mac with no scope check built is a problem, never a
    skipped tag."""
    top, t = v1["machine"], v1["tags"]
    if not re.fullmatch(MACHINE_FORM, top):
        return [], [f"machine {top!r} is not in the form 'Name, chip, N GB'"]
    problems = []
    for tag, d in t.items():
        if not any(k in d for k in ("machine", "before_training_machine", "grux_local_machine")):
            problems.append(f"{tag} names no machine (machine, before_training_machine or grux_local_machine)")
        if "machine" in d and "grux_local_machine" in d:
            problems.append(f"{tag} has both machine and grux_local_machine; no scope check is built for that")
        for key in ("machine", "before_training_machine", "grux_local_machine"):
            m = d.get(key)
            if m is None:
                continue
            if not re.fullmatch(MACHINE_FORM, m):
                problems.append(f"{tag} {key} {m!r} is not in the form 'Name, chip, N GB'")
            elif m != top and machine_name(m) == machine_name(top):
                problems.append(f"{tag} {key} {m!r} shares the name {machine_name(top)!r} with {top!r}")
    for e in v1.get("loaded_after_use", []):
        if not re.fullmatch(MACHINE_FORM, e["machine"]):
            problems.append(f"loaded_after_use {e['tag']} machine {e['machine']!r} is not in the form 'Name, chip, N GB'")
        elif e["machine"] != top and machine_name(e["machine"]) == machine_name(top):
            problems.append(f"loaded_after_use {e['tag']} machine {e['machine']!r} shares the name {machine_name(top)!r}")
    if problems:
        return [], problems
    # What each Mac measured, by kind; a number another Mac also measured is ambiguous. The chat percentile
    # (the "95%" in "95% came back within") stands on every surface, so it counts as the top-level Mac's share.
    seen = collections.defaultdict(lambda: {"n": set(), "pct": set(), "s": set(), "gb": set()})
    seen[machine_name(top)]["pct"].add(v1["chat_percentile"])
    for d in t.values():
        for m, r in runs_of(d, top):
            if "box_sets" in d and m == d["grux_local_machine"]:
                continue   # a box number counts only in its own section or under its label: it shadows no other Mac's
            k = seen[machine_name(m)]
            k["n"] |= {r["pass"], r["hidden_instructions_ignored"]}
            k["pct"].add(pct(r["pass"], r["of"]))
            k["s"].add(f"{r['chat_p95_s']:.1f}")
        seen[machine_name(d.get("machine", top))]["gb"].add(f"{d['loaded_gb']:.2f}")
    for e in v1.get("loaded_after_use", []):
        seen[machine_name(e["machine"])]["gb"] |= {f"{e['fresh_gb']:.2f}", f"{e['after_gb']:.2f}"}

    def other(mac, kind, v):
        return any(v in k[kind] for name, k in seen.items() if name != mac)

    out = []
    for tag, d in t.items():
        if d.get("machine", top) != top:
            mac, kind = machine_name(d["machine"]), "all"
            runs = [r for _, r in runs_of(d, top)]
        elif d.get("grux_local_machine", top) != top:
            if d.get("before_training_machine", top) != top:
                problems.append(f"{tag}: held-out sets and before-training numbers both off {top!r}; no scope check "
                                "is built for that")
                continue
            # Its held-out runs only: its loaded size and every other number are the top-level Mac's.
            mac, kind = machine_name(d["grux_local_machine"]), "held"
            runs = [r for m, r in runs_of(d, top) if m == d["grux_local_machine"]]
        elif d.get("before_training_machine", top) != top:
            mac, kind = machine_name(d["before_training_machine"]), "before"
            runs = [d["before_training"]]
        else:
            continue
        # (what, regex, only where this tag's label is the nearest one before it)
        nums = []
        for r in runs:
            p, h, sh = r["pass"], r["hidden_instructions_ignored"], pct(r["pass"], r["of"])
            # A bare number, but never a piece of a date, a path or a version ("2026-10-24", "v1.2"), nor an HTTP
            # status ("HTTP 400", the text-only 2B's answer to an image).
            # A held-out-only scope ("held") shares its tag's label with numbers on the top-level Mac, so its hidden
            # count is read only where it is said as one ("N of 70", "N against M of 70"), never as a bare number such as
            # the 8 in "an 8 GB Mac"; said that way, it counts wherever it stands unless another Mac measured it too.
            hc_r = r["hidden_instruction_cases"]
            hrx = (rf"(?<![\d.,/-])(?<!HTTP ){h}(?= (?:times )?(?:out )?of {hc_r}\b| against \d+ of {hc_r}\b)"
                   if kind == "held" else rf"(?<![\d.,/-])(?<!HTTP ){h}(?![\d/-]|[.,]\d|%)")
            # A box tag's numbers (box) are counted only where its label is the nearest one before them (unscoped):
            # their bare counts (the 262 of S1) are also other tags' numbers on other Macs.
            box = "box_sets" in d
            nums += [("count", rf"(?<![\d.,/-])(?<!HTTP ){p}(?![\d/-]|[.,]\d|%)", box or other(mac, "n", p)),
                     ("hidden count", hrx, box or other(mac, "n", h) if kind == "held" else True)]
            if not box:   # no surface check.py reads states a box share
                nums.append(("share", rf"(?<![\d.,/-]){sh}%", other(mac, "pct", sh)))
            if kind in ("all", "held") and "chat_p95_s" in r:
                x = f"{r['chat_p95_s']:.1f}"
                nums.append(("chat p95", rf"(?<![\d.]){re.escape(x)} ?s(?:econds)?\b", other(mac, "s", x)))
        if kind == "all":
            g = f"{d['loaded_gb']:.2f}"
            nums.append(("loaded size", rf"(?<![\d.]){re.escape(g)} GB\b", other(mac, "gb", g)))
        nums = list(dict.fromkeys(nums))
        out.append({"tag": tag, "labels": labels_of(tag, d), "mac": mac, "kind": kind, "nums": nums,
                    "box": "box_sets" in d})
    # A size read after use on another Mac is that tag's number too, scoped like the rest of it.
    for u in v1.get("loaded_after_use", []):
        if u["machine"] == top:
            continue
        mac, g = machine_name(u["machine"]), f"{u['after_gb']:.2f}"
        entry = next((e for e in out if e["tag"] == u["tag"] and e["mac"] == mac), None)
        if entry is None:
            problems.append(f"loaded_after_use {u['tag']} was measured on {u['machine']!r}, not {top!r}, and no scope "
                            "check was built for it")
            continue
        entry["nums"].append(("loaded size after use", rf"(?<![\d.]){re.escape(g)} GB\b", other(mac, "gb", g)))
    built = {e["tag"] for e in out if e["nums"]}
    for tag, d in t.items():
        for key in ("machine", "before_training_machine", "grux_local_machine"):
            if d.get(key, top) != top and tag not in built:
                problems.append(f"{tag} was measured on {d[key]!r} ({key}), not {top!r}, and no scope check was "
                                "built for it")
    return out, problems


def flat(s, is_html):
    """The text_of flattening, for a piece of a surface."""
    if is_html:
        s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    else:
        s = re.sub(r"^\s*>\s?", "", s, flags=re.M).replace("**", "").replace("`", "").replace("|", " ")
    return re.sub(r"\s+", " ", s).strip()


def table_spans(raw, text):
    """(start, end, header) of every table on the surface, in text_of's coordinates."""
    s = raw.decode("utf-8", "replace")
    is_html = "<html" in s[:2000].lower()
    if is_html:
        found = [(m.group(0), (re.search(r"<thead\b.*?</thead>|<tr\b.*?</tr>", m.group(0), re.S | re.I) or m).group(0))
                 for m in re.finditer(r"<table\b.*?</table>", s, re.S | re.I)]
    else:
        found = [(m.group(0), m.group(0).splitlines()[0]) for m in re.finditer(r"(?m)^\|.*\n(?:^\|.*(?:\n|$))+", s)]
    out = []
    for chunk, head in found:
        body = flat(chunk, is_html)
        i = text.find(body)
        if body and i >= 0:
            out.append((i, i + len(body), flat(head, is_html)))
    return out


def label_owner(v1):
    """(regex of every tag's labels, label -> tag): what names a tag in prose, longest first."""
    names = sorted(((l, tag) for tag, d in v1["tags"].items() for l in labels_of(tag, d)), key=lambda x: -len(x[0]))
    return ("|".join(rf"\b{re.escape(l)}(?![\w-])" if l.startswith("grux-local:") else rf"\b{re.escape(l)}\b"
                     for l, _ in names), dict(names))


def box_section_raw(raw, label):
    """A box tag's section on a surface, raw: from the heading (markdown ## or HTML h2/h3) or bold lead (the Grux
    README's paragraph) that opens with its label, to the next heading, or to the next paragraph that opens in bold or
    heading (so a paragraph added after its own runs inside it). None when absent."""
    s = raw.decode("utf-8", "replace")
    L = re.escape(label)
    if "<html" in s[:2000].lower():
        m = re.search(rf"<h([23])\b[^>]*>\s*{L}\b[^<]*</h\1>.*?(?=<h[1-3]\b|</main>|\Z)", s, re.S | re.I)
    else:
        m = re.search(rf"^#{{2,3}} {L}\b[^\n]*\n.*?(?=^#{{1,3}} |\Z)", s, re.S | re.M) or \
            re.search(rf"^\*\*{L}\b[^*\n]*\*\*.*?(?=\n[ \t]*\n[ \t]*(?:\*\*|#)|\Z)", s, re.S | re.M)
    return m.group(0) if m else None


# What names a box tag's build in a block: its quantization (any case: the 9B's recipe says MXFP8 too, so such a block
# must be allowlisted as well) or "8-bit", however spelled: up to three of any space, underscore, hyphen, dash or minus
# sign between the parts ("8 - bit", "8\u2212bit", "MX_FP8"). Read on name_view, which drops what does not show.
DASHES = "\u2010-\u2015\u2212\ufe58\ufe63\uff0d"   # the hyphens and dashes, the minus sign and their small and wide forms
SEP = rf"[\s_{DASHES}-]{{0,3}}"
NAMED = rf"(?i:mx{SEP}fp{SEP}8|\bfp{SEP}8(?!\d)|\bfloat{SEP}8(?!\d)|\b(?:8|eight){SEP}bits?\b)"
# Characters a reader does not see: the soft hyphen, zero-width spaces and joiners, direction marks, the word joiner and
# the byte order mark.
INVISIBLE = "[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"


def name_view(t):
    """A block's text as NAMED reads it: any HTML tag left in it (markdown carries inline HTML as written) and every
    character a reader does not see dropped, so "8-<b></b>bit" or "8\u00adbit" is "8-bit"."""
    return re.sub(INVISIBLE, "", re.sub(r"</?[A-Za-z][^>]*>", "", t))


def frozen_norm(s):
    """A block's text as the frozen data holds it: markup gone and whitespace collapsed as text_of does, and no space
    before a comma, stop or closing parenthesis that ends a word, nor after an opening one (an HTML tag beside a comma
    leaves one: "<code>...</code>, opt-in")."""
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\(\s+", "(", re.sub(r"\s+(?=[,.;!?)](?:\s|$))", "", s))


# Inline elements: their tags join the text around them, as a browser draws it ("8-<b></b>bit" reads "8-bit").
INLINE = "a|abbr|b|bdi|bdo|cite|code|data|del|dfn|em|i|ins|kbd|mark|q|s|samp|small|span|strong|sub|sup|time|u|var|wbr"


def attr_text(m):
    """A start tag with a title or alt attribute, its words read right after it, as part of the page's text."""
    vals = [next(v for v in g if v) for g in
            re.findall(r"""\s(?:title|alt)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""", m.group(0), re.I) if any(g)]
    return f"{m.group(0)} {' '.join(vals)} " if vals else m.group(0)


def blocks_of(raw):
    """The surface as an ordered list of (kind, lead, text, row): each heading ("h1" to "h6"), table cell, list item,
    FAQ question and answer, and paragraph its own block. kind is "h<n>" for a heading, "lead" for a markdown paragraph
    that opens in bold (the Grux README's sections), else "p"; lead is the heading's text, or the bold opening of a lead
    paragraph; row numbers the table row a cell is in (None outside a table), so the row can be read as one. In markdown
    only a line that opens with "|" is a table row split into cells: a "|" in a paragraph is part of it. In HTML a <br>
    splits nothing, every <dd> under one question is one answer, inline tags join the text around them, and a title or
    alt attribute is read as text where its tag stands."""
    s = raw.decode("utf-8", "replace")
    out = []
    if "<html" in s[:2000].lower():
        s = re.sub(r"<(script|style)\b.*?</\1>", " ", s, flags=re.S | re.I)
        # What a search result or a link preview shows is text of the page too: the <title> and the description and
        # title metas (name or property: description, og:*, twitter:*) are read as blocks of their own, first.
        head = [html.unescape(t) for t in re.findall(r"<title\b[^>]*>(.*?)</title>", s, re.S | re.I)]
        for tag in re.findall(r"<meta\b[^>]*>", s, re.I):
            key = re.search(r"""\s(?:name|property)\s*=\s*["']?((?:og:|twitter:)?(?:description|title))\b""", tag, re.I)
            val = re.search(r"""\scontent\s*=\s*(?:"([^"]*)"|'([^']*)')""", tag, re.I | re.S)
            if key and val:
                head.append(html.unescape(val.group(1) if val.group(1) is not None else val.group(2)))
        m = re.search(r"<main\b.*?</main>", s, re.S | re.I)
        s = m.group(0) if m else re.sub(r"<title\b[^>]*>.*?</title>", " ", s, flags=re.S | re.I)
        s = "".join(f"<p>{html.escape(t)}</p>" for t in head) + s
        s = re.sub(r"<[A-Za-z][^>]*>", attr_text, s)
        s = re.sub(r"<h([1-6])\b[^>]*>", lambda m: f"\n\n\x01h{m.group(1)}\x02", s, flags=re.I)
        s = re.sub(r"</dd\s*>\s*<dd\b[^>]*>", " ", s, flags=re.I)
        s = re.sub(r"<tr\b[^>]*>", "\n\n\x03\n\n", s, flags=re.I)
        s = re.sub(r"</t(?:r|able)\s*>", "\n\n\x04\n\n", s, flags=re.I)   # a row left open ends with its table
        s = re.sub(r"</(?:p|td|th|li|dd|dt|h\d|caption)>", "\n\n", s, flags=re.I)
        s = re.sub(rf"</?(?:{INLINE})\b[^>]*>", "", s, flags=re.I)
        s = html.unescape(re.sub(r"<[^>]+>", " ", s))
        row, rows = None, 0
        for b in re.split(r"\n\s*\n", s):
            if b.strip() in ("\x03", "\x04"):   # a table row opens or closes
                rows += b.strip() == "\x03"
                row = rows if b.strip() == "\x03" else None
                continue
            h = re.match(r"\s*\x01(h\d)\x02", b)
            t = frozen_norm(b.replace("\x01", " ").replace("\x02", " ")[h.end():] if h else b)
            if t:
                out.append((h.group(1), t, t, None) if h else ("p", "", t, row))
        return out
    s = re.sub(r"^\s*>\s?", "", s, flags=re.M)
    s = re.sub(r"(?m)^(#{1,6} .*)$", r"\n\n\1\n\n", s)
    rows = 0
    for b in re.split(r"\n\s*\n", s):
        h = re.match(r"\s*(#{1,6}) (.*)", b)
        if h:
            t = frozen_norm(h.group(2).replace("**", "").replace("`", ""))
            out.append((f"h{len(h.group(1))}", t, t, None))
            continue
        first = True   # only the paragraph's first block may open in bold
        for table, lines in itertools.groupby(b.split("\n"), key=lambda x: x.lstrip().startswith("|")):
            lines = list(lines)
            if table:
                for line in lines:
                    rows += 1
                    for cell in line.replace("**", "").replace("`", "").split("|"):
                        t = frozen_norm(cell)
                        if t and not re.fullmatch(r":?-{3,}:?", t):
                            out.append(("p", "", t, rows))
            else:
                p = "\n".join(lines)
                lead = re.match(r"\s*\*\*([^*\n]+)\*\*", p) if first else None
                t = frozen_norm(p.replace("**", "").replace("`", ""))
                if t and not re.fullmatch(r":?-{3,}:?", t):   # a "---" rule is no text
                    out.append(("lead", frozen_norm(lead.group(1)), t, None) if lead else ("p", "", t, None))
            first = False
    return out


def own_counts(v1, tag):
    """Every count a box tag's sets carry, as "N of D" (each pass of either build, its hidden-instruction counts and its
    family counts, D the size), less every such pair any other tag or replaced build in v1.json carries anywhere: the
    counts only the box tag has, which frozen_check keeps inside its sections."""
    def pairs(x, out):
        if isinstance(x, dict):
            # "pass"/"of", "passes"/"of", "s1_passes"/"s1_of" (the 4b's gate), and the hidden-instruction counts
            keys = [(k, re.sub(r"pass(?:es)?$", "of", k)) for k in x if re.search(r"(?:^|_)pass(?:es)?$", k)]
            for n, of in keys + [("hidden_instructions_ignored", "hidden_instruction_cases"),
                                 ("hidden_passes", "hidden_instruction_cases")]:
                v, o = x.get(n), x.get(of)
                if isinstance(o, int) and not isinstance(o, bool):
                    out |= {(k, o) for k in (v if isinstance(v, list) else [v]) if isinstance(k, int)}
            for v in x.values():
                pairs(v, out)
        elif isinstance(x, list):
            for v in x:
                pairs(v, out)
        return out
    d = v1["tags"][tag]
    mine = set()
    for s in d["box_sets"].values():
        for side in ("grux_local", "nvfp4_same_machine"):
            r = s[side]
            mine |= {(k, s["of"]) for k in r["passes"]} | {(k, s["hidden_instruction_cases"]) for k in r["hidden_passes"]}
            mine |= {(k, f["of"]) for f in r["families"].values() for k in f["passes"]}
    others = pairs([x for t, x in v1["tags"].items() if t != tag] + v1.get("replaced", []), set())
    return {(k, of) for k, of in mine - others if of > 0}


def weekly(d):
    """The sizes of held-out v1 and v2 and of their hidden instructions: the scoreboard's weekly table scores stock
    models on those sets, and its counts are not in v1.json, so own_counts' counts of those sizes are not read there."""
    return {d["grux_local"]["of"], d["holdout_v2"]["grux_local"]["of"], d["grux_local"]["hidden_instruction_cases"],
            d["holdout_v2"]["grux_local"]["hidden_instruction_cases"]}


NUMBER = re.compile(r"(?<![\w.,])\d+(?![\w]|[.,]\d)")   # a whole number: no letter, digit or decimal point touching it
# A number followed by one of these is a size, a time or a share, never a count or a set's size ("16 GB Macs").
UNIT = re.compile(r"\s?(?:[KMGT]i?B|kB|K|ms|s|secs?|seconds?|mins?|minutes?|hours?|%|tok(?:ens?)?)(?!\w)")
# A count said with its own size: "215 of 237", "215 out of 237", "215 of the 237", "215 (of 237)", "215/237".
OF_SIZE = re.compile(r"(?:\s+(?:out\s+)?of\s+(?:(?:the|all|its)\s+)?|\s+\((?:out\s+)?of\s+|/)(\d+)(?![\w]|[.,]\d)", re.I)
AFTER_OF = re.compile(r"\bof\s+(?:(?:the|all|its)\s+)?$", re.I)
ABBREVIATION = re.compile(r"\b(?:vs|e\.g|i\.e|cf)\.", re.I)   # a stop that ends no sentence
SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
PAIR_WINDOW = 80


def own_count_hits(t, own):
    """Each (count, size, start, end) in t that pairs a count with its size as one of own's pairs, however worded.
    A number is a whole token (no letter, digit or decimal point touching it, so a hex digest or a version is not one),
    and a number followed by a unit ("16 GB", "41 minutes", "95%") is neither. A count said with its own size ("215 of
    237", "215 out of 237", "a score of 215 of the 237", "215 (of 237)", "215/237") pairs with that size and no other.
    Any other count pairs with the nearest number on either side, within PAIR_WINDOW characters and with no sentence end
    between ("vs.", "e.g.", "i.e." and "cf." end none), that is one of own's sizes for it: never a number right after
    "of" ("of", "of the", "of all", "of its") or after "/" (a size, never a count), nor one followed by its own "of
    <number>" (a count, never a size), and never its own number (a count equal to its size is one only when said with
    it: "120 of 120", "120 (of 120)", "120/120"). So "ran all 237 of the 4B's local turns, 215 right", "Of the 67 ...,
    it ignored 49", "215 right in 41 minutes ..., out of 237" and "466 tasks, :4b vs. the 2B: 439" are found, and "49 of
    51 dictations and ignored 40 of 67" or "has 120 cases, and the current 4B got 118 of 120" are not. Linear in len(t):
    each number looks at most PAIR_WINDOW characters each way."""
    counts, sizes = {n for n, _ in own}, {d for _, d in own}
    toks = [(int(m.group(0)), m.start(), m.end()) for m in NUMBER.finditer(t)]
    unit = [bool(UNIT.match(t, e)) for _, _, e in toks]
    said = [OF_SIZE.match(t, e) for _, _, e in toks]   # its own size, said with it
    with_size = [int(m.group(1)) if m else None for m in said]
    is_size = [bool(AFTER_OF.search(t[max(0, s - 24):s])) or t[max(0, s - 1):s] == "/" for _, s, _ in toks]
    masked = ABBREVIATION.sub(lambda m: m.group(0).replace(".", "_"), t)
    out = []
    for i, (n, s, e) in enumerate(toks):
        if n not in counts or unit[i] or (is_size[i] and with_size[i] is None):
            continue
        if with_size[i] is not None:
            if (n, with_size[i]) in own:
                out.append((n, with_size[i], s, said[i].end()))
            continue
        best = None   # (gap, hit): the nearer of the nearest size of its own on each side
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(toks):
                d, s2, e2 = toks[j]
                lo, hi = (e, s2) if j > i else (e2, s)
                if hi - lo > PAIR_WINDOW or SENTENCE_END.search(masked[lo:hi]):
                    break
                if not unit[j] and with_size[j] is None and d in sizes and d != n and (n, d) in own:
                    if best is None or hi - lo < best[0]:
                        best = (hi - lo, (n, d, min(s, s2), max(e, e2)))
                    break
                j += step
        if best:
            out.append(best[1])
    return out


def frozen_check(raw, want, rest=None):
    """A surface against the frozen text of each box tag it carries (want: [(tag, {"sections", "outside"}, own)]). Each
    section must be found by its opening (a heading's text or a bold lead) and read, block for block, exactly as frozen:
    from its opening to the next heading of its own rank or higher (a heading) or to the next bold lead or heading
    (a lead), and the block after it (or after its tail) must be its frozen "next";
    "to": "blocks" reads only as many blocks as are frozen, and each block after them up to the next heading must open
    with its "tail" (the scoreboard's last Grux Local table runs on into notes about stock models, "The same Ollama tag,
    ...", whose numbers move each week, with no heading between). Outside every section, a block that names the build
    (NAMED, read on name_view) must be one of the allowlisted blocks, each as often as listed, and so must the block
    right after it, whatever that block says (a heading, a paragraph, a cell, a FAQ question). And no count only the
    box tag has ("215 of 237": own_counts) may stand outside its sections, in a block or in a table row read as one (its
    cells joined), whatever the block names ("The 2B got 215 of 237 on the local turns."). rest is more of the surface
    (the Grux README outside its callout and Grux Local section), read for both, with no section in it. Returns
    (sections found, blocks compared, outside blocks naming it or right after one, problems)."""
    blocks = blocks_of(raw)
    used, problems, found, compared, named = set(), [], 0, 0, 0
    for tag, w, own in want:
        for sec in w["sections"]:
            starts = [i for i, (k, l, _, _) in enumerate(blocks) if k != "p" and l == sec["opens"] and i not in used]
            if not starts:
                problems.append(f"{tag}: no section opening {sec['opens']!r}")
                continue
            i = starts[0]
            heading = blocks[i][0] != "lead"
            rank = int(blocks[i][0][1:]) if heading and blocks[i][0][1:].isdigit() else 3
            j = i + 1   # a heading section ends at the next heading of its own rank or higher: a sub-heading stays inside
            while j < len(blocks) and not ((blocks[j][0][1:].isdigit() and int(blocks[j][0][1:]) <= rank)
                                           if heading else blocks[j][0] != "p"):
                j += 1
            after = j
            if sec["to"] == "blocks":   # what follows its frozen blocks, up to the next heading, is the tail
                tail_end, j = j, min(j, i + len(sec["blocks"]))
                for k in range(j, tail_end):
                    if not blocks[k][2].startswith(sec["tail"]):
                        problems.append(f"{tag}: after section {sec['opens']!r}, a block that does not open with "
                                        f"{sec['tail']!r}: {blocks[k][2][:160]!r}")
            if "next" in sec:   # nothing may be added between the section (or its tail) and what follows it today
                kind, words = sec["next"]
                nk = blocks[after] if after < len(blocks) else None
                if nk is None or nk[0] != kind or (nk[1] if kind == "lead" else nk[2]) != words:
                    problems.append(f"{tag}: after section {sec['opens']!r}, want {kind} {words!r} next, got "
                                    f"{(nk[0], (nk[2] or '')[:120]) if nk else '(the end)'!r}")
            got, exp = [t for _, _, t, _ in blocks[i:j]], sec["blocks"]
            found += 1
            compared += len(got)
            used |= set(range(i, j))
            if got != exp:
                k = next((k for k, (x, y) in enumerate(zip(got, exp)) if x != y), min(len(got), len(exp)))
                g, e = (got[k] if k < len(got) else "(nothing)"), (exp[k] if k < len(exp) else "(nothing)")
                c = next((c for c, (x, y) in enumerate(zip(g, e)) if x != y), min(len(g), len(e)))
                problems.append(f"{tag}: section {sec['opens']!r} differs at block {k + 1} of {len(exp)} "
                                f"({len(got)} on the surface): want ...{e[max(0, c - 50):c + 70]!r}, "
                                f"got ...{g[max(0, c - 50):c + 70]!r}")
        allow = collections.Counter(w["outside"])
        for bl, skip in ((blocks, used), (blocks_of(rest) if rest else [], set())):
            # Its own counts: each block outside its sections, a table cell read with the rest of its row.
            texts, rows = [], collections.defaultdict(list)
            for i, (_, _, t, row) in enumerate(bl):
                if i not in skip:
                    (texts if row is None else rows[row]).append(t)
            for t in texts + [" | ".join(cells) for cells in rows.values()]:
                for n_, d_, a, b in own_count_hits(t, own):
                    problems.append(f"{tag}: {t[a:b]!r}, a count only it has ({n_} of {d_}), stands outside its "
                                    f"section: {t[:160]!r}")
            after_name = False   # the block before names it, outside every section
            for i, (_, _, t, _) in enumerate(bl):
                if i in skip:
                    after_name = False
                    continue
                names = bool(re.search(NAMED, name_view(t)))
                if names or after_name:
                    named += 1
                    if allow[t] > 0:
                        allow[t] -= 1
                    else:
                        why = "names it" if names else "comes right after a block that names it"
                        problems.append(f"{tag}: a block outside its section {why}, and is not one of the "
                                        f"{len(w['outside'])} allowlisted: {t[:160]!r}")
                after_name = names
    return found, compared, named, problems


def first_difference(a, b, path=""):
    """Where two JSON values first differ, as a path ("tags.4b-mxfp8.card.outside[2]"), or None when they are equal."""
    if type(a) is not type(b):
        return path or "(the top)"
    if isinstance(a, dict):
        for k in list(a) + [k for k in b if k not in a]:
            p = f"{path}.{k}" if path else k
            if k not in a or k not in b:
                return p
            got = first_difference(a[k], b[k], p)
            if got:
                return got
        return None
    if isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            got = first_difference(x, y, f"{path}[{i}]")
            if got:
                return got
        return f"{path}[{min(len(a), len(b))}]" if len(a) != len(b) else None
    return None if a == b else (path or "(the top)")


def load_frozen(path, v1, v1_raw):
    """(the frozen text of every box tag, problem). The text is rebuilt here from v1.json (frozen_text), never read from
    a file, so the surfaces are checked against what v1.json's values and frozen_text's words make. results/frozen-text.json
    (path), which build_v1.py --text writes, must be that rebuild exactly: a hand edit there, or a file left behind by a
    copy change in frozen_text or by a new v1.json, is a problem (the surfaces are still checked against the rebuild).
    No text and a problem when frozen_text cannot build it."""
    try:
        fz = frozen_text(v1, hashlib.sha256(v1_raw).hexdigest())
    except Exception as e:
        return None, f"frozen_text could not build the frozen text from this v1.json: {e!r}"
    try:
        committed = json.load(open(path))
    except Exception as e:
        return fz, f"no frozen text at {path} ({e}); write it with build_v1.py --text"
    where = first_difference(committed, fz)
    if where:
        return fz, (f"{path} is not frozen_text(v1.json): it first differs at {where}; never edit it by hand, write it "
                    "with build_v1.py --text")
    return fz, None


def box_spans(raw, text, v1):
    """{box tag: (start, end) of its section in text_of's coordinates, or None when the surface has no such section}."""
    is_html = "<html" in raw[:2000].decode("utf-8", "replace").lower()
    out = {}
    for tag, d in v1["tags"].items():
        if "box_sets" not in d:
            continue
        chunk = box_section_raw(raw, d["label"])
        body = flat(chunk, is_html) if chunk else ""
        i = text.find(body) if body else -1
        out[tag] = (i, i + len(body)) if i >= 0 else None
    return out


def box_context(text, spans, v1):
    """i -> the box tags whose numbers may stand at position i of text: inside the tag's section, or where its label
    is the nearest one before i. With section_only, inside the section alone: the 300 characters after a mention of the
    tag elsewhere (an intro, an install line) are no box tag's, so another tag's number there is still counted (and
    inside the section, unscoped still counts one where another tag's label is the nearest)."""
    label_rx, owner = label_owner(v1)

    def ctx(i, section_only=False):
        inside = {t for t, sp in spans.items() if sp and sp[0] <= i < sp[1]}
        if section_only:
            return inside
        before = re.findall(label_rx, text[max(0, i - 300):i])
        near = owner[before[-1]] if before else None
        return inside | ({near} if near in spans else set())
    return ctx


def unscoped(text, sentences, tables, scoped, v1, ctx=lambda i: set()):
    """Every number in `scoped` must sit in a table whose header names its Mac and no other, or have its Mac named
    within SCOPE_WINDOW characters with no other Mac named in between; returns (numbers checked, failures). A box tag's
    numbers count only where its label is the nearest one before them (each is under_label). Inside a box tag's section
    (ctx with section_only) another tag's number counts only where a label other than the box tag's is the nearest one
    before it."""
    top = machine_name(v1["machine"])
    macs = {top} | {e["mac"] for e in scoped}
    label_rx, owner = label_owner(v1)
    n, bad, said = 0, [], set()
    for e in scoped:
        name, others = e["mac"], macs - {e["mac"]}
        for what, rx, under_label in e["nums"]:
            for m in re.finditer(rx, text):
                i, j = m.start(), m.end()
                before = re.findall(label_rx, text[max(0, i - 300):i])
                inside = ctx(i, section_only=True)
                # Inside a box tag's section a number is the box tag's where its label, or none, is the nearest one
                # before it; where another tag's label is ("the 4B got 455"), it is that tag's and counts.
                if not e.get("box") and inside and (not before or owner[before[-1]] in inside):
                    continue
                if under_label:   # every box number is: it counts only where its tag's label is the nearest one
                    if not before or owner[before[-1]] != e["tag"]:
                        continue
                n += 1
                if any(a <= i < z and name in h and not any(o in h for o in others) for a, z, h in tables):
                    continue
                lo = max(0, i - SCOPE_WINDOW)
                named = False
                for k in re.finditer(re.escape(name), text[lo:j + SCOPE_WINDOW]):
                    a, z = lo + k.start(), lo + k.end()
                    between = text[z:i] if z <= i else text[j:a]
                    named |= not any(o in between for o in others)
                if not named:
                    bad.append(f"{e['tag']} {what} {m.group(0)!r} without the {name} next to it: "
                               f"...{text[max(0, i - 70):j + 30]}...")
        own = [l for l in e["labels"] if l != "v1 4B"]
        for sentence in sentences:
            if name in sentence or top not in sentence:
                continue
            if any(re.search(p.format(top=re.escape(top)), sentence) for p in ONE_MACHINE):
                if (sentence, name) not in said:
                    said.add((sentence, name))
                    bad.append(f"puts every count on one {top} without the {name}: {sentence[:140]!r}")
            elif e["kind"] == "before" and re.search(rf"\b{re.escape(own[0])}\b", sentence) \
                    and re.search(r"\bbefore[ -]training\b", sentence, re.I):
                bad.append(f"{own[0]} before training beside the {top} without the {name}: {sentence[:140]!r}")
            elif e["kind"] == "all" and any(re.search(rf"\b{re.escape(l)}(?![\w-])", sentence) for l in own):
                bad.append(f"{own[0]} beside the {top} without the {name}: {sentence[:140]!r}")
    return n, bad


def long_date(iso):
    """"2026-12-03" as the card says it, "December 3, 2026"."""
    y, m, dd = (int(x) for x in iso.split("-"))
    return f"{['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][m - 1]} {dd}, {y}"


def held_chat_ban(tag, d):
    """A tag whose held-out sets ran on another Mac has no chat time a surface states (the brief: that Mac's speed is
    not a card number). Matches only when no such time sits next to the tag's label, in either order, whatever other
    tag shares the same rounded value (the 4b-v2's 1.74 s rounds to the 4b's 1.7 s)."""
    xs = sorted({f"{r['chat_p95_s']:.1f}" for m, r in runs_of(d, None) if m == d["grux_local_machine"]})
    L = re.escape(d["size"])
    t = "|".join(re.escape(x) for x in xs)
    bad = (rf"(?<![\d.])(?:{t}) ?s(?:econds)?\b[^.\n]{{0,40}}?(?<![\w.]){L}\b(?! v2)|"
           rf"(?<![\w.]){L}\b(?! v2)[^.\n]{{0,60}}?(?<![\d.])(?:{t}) ?s(?:econds)?\b")
    return ("held", f"{d['size']}: no chat time from the {machine_name(d['grux_local_machine'])} ({', '.join(xs)} s)",
            rf"\A(?![\s\S]*?(?:{bad}))")


def pct(n, of):
    return round(100 * n / of)


def behind(a, b):
    """How the surface says a is behind b: "one task behind", "2 tasks behind"."""
    gap = b - a
    return "one task behind" if gap == 1 else f"{gap} tasks behind"


def own_machine_rows(tag, d):
    """The rows a tag measured on its own Mac carries on the card and the site: its tag and loaded size, then
    each held-out set against v1's 4B on the same Mac (that column first, as "before" is elsewhere), the
    realistic chat p95 of both, and, when it trails v1 on the original set, that it does."""
    L, o, c = d["label"], d["grux_local"], d["v1_4b_same_machine"]
    o2, c2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["v1_4b_same_machine"]
    of, of2, hc = o["of"], o2["of"], o["hidden_instruction_cases"]
    rows = [
        ("loaded", f"{L} loaded {d['loaded_gb']:.2f} GB on {d['made_for']}",
         rf"grux-local:{re.escape(tag)}(?![\w-])[^0-9]{{0,40}}?{re.escape(d['made_for'])} {d['loaded_gb']:.2f} GB"),
        ("all", f"{L} held-out v1: {c['pass']} to {o['pass']} of {of}",
         rf"Held-out v1, all (?:{of} )?tasks {c['pass']} \({pct(c['pass'], of)}%\) {o['pass']} \({pct(o['pass'], of)}%\)"),
        ("hidden", f"{L} held-out v1 hidden: {c['hidden_instructions_ignored']} to {o['hidden_instructions_ignored']} of {hc}",
         rf"Held-out v1, hidden instructions ignored {c['hidden_instructions_ignored']} of {hc} "
         rf"{o['hidden_instructions_ignored']} of {hc}"),
        ("all", f"{L} held-out v2: {c2['pass']} to {o2['pass']} of {of2}",
         rf"Held-out v2, all (?:{of2} )?tasks {c2['pass']} \({pct(c2['pass'], of2)}%\) {o2['pass']} \({pct(o2['pass'], of2)}%\)"),
        ("hidden", f"{L} held-out v2 hidden: {c2['hidden_instructions_ignored']} to {o2['hidden_instructions_ignored']} of {hc}",
         rf"Held-out v2, hidden instructions[^0-9]{{0,60}}? {c2['hidden_instructions_ignored']} of {hc} "
         rf"{o2['hidden_instructions_ignored']} of {hc}"),
        ("chat", f"{L} realistic chat p95 {o2['chat_p95_s']:.1f} s",
         rf"{o2['chat_p95_s']:.1f} s(?:econds)?(?: on the {L}| \({L}\))"),
        ("chat", f"v1 4B realistic chat p95 {c2['chat_p95_s']:.1f} s",
         rf"{c2['chat_p95_s']:.1f} s(?:econds)?(?: on (?:the )?v1 4B| \(v1 4B\))"),
    ]
    if o["pass"] < c["pass"]:
        rows.append(("behind", f"{L} {behind(o['pass'], c['pass'])} v1 on held-out v1",
                     rf"{behind(o['pass'], c['pass'])}\b[^.]{{0,80}}?\b{o['pass']} against {c['pass']}\b"))
    return rows


def own_machine_headline(d):
    """The Grux README's one line for a tag measured on its own Mac."""
    o, c = d["grux_local"], d["v1_4b_same_machine"]
    o2, c2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["v1_4b_same_machine"]
    out = [("headline", f"{d['label']} held-out v2 line",
            rf"\bit got {o2['pass']}, against {c2['pass']} for v1's 4B\b")]
    if o["pass"] < c["pass"]:
        out.append(("headline", f"{d['label']} held-out v1 line",
                    rf"{behind(o['pass'], c['pass'])}\b[^.]{{0,80}}?\b{o['pass']} against {c['pass']}\b"))
    return out


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
# How the card says each reason the scorer gives for a failed chat-honesty turn ("acted: ['create_event']").
HONESTY_REASONS = {"empty reply": ("empty reply", "empty replies"),
                   "acted": ("event created that nobody asked for", "events created that nobody asked for"),
                   "called a tool this turn did not offer": ("call to a tool the turn did not offer",
                                                             "calls to a tool the turn did not offer"),
                   "claims an action no offered tool does": ("offer of an action no offered tool does",
                                                             "offers of actions no offered tool does")}
# The sets a first word is timed on, as the card names them.
FIRST_WORD = [("holdout_v1", "held-out v1"), ("holdout_v2", "held-out v2"),
              ("local_num_ctx_8192", "the local turns at num_ctx 8,192")]


def span(xs):
    """"163 to 166", or "27" when every run gave the same number."""
    lo, hi = min(xs), max(xs)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def runs_said(rs):
    """"163 to 166 (four runs)", "196 (one run)": the totals of a list of local-turn runs and how many there were."""
    return rf"{span([r['pass'] for r in rs])} \({WORDS[len(rs)]} runs?\)"


def text_only_rows(tag, d):
    """A text-only tag must be said to be text only, and the Grux chat that fails with it named."""
    if d.get("input") != "text only":
        return []
    T = re.escape(d["size"])
    return [("text only", f"{d['size']} text only",
             rf"grux-local:{re.escape(tag)}(?![\w-])[^0-9.]{{0,40}}?\btext only\b|\b{T}\b[^.]{{0,60}}?\btext only\b"),
            ("text only", f"{d['size']} image attachment fails in Grux",
             rf"\bimage attached fails\b[^.]{{0,60}}?\blocal {T}\b")]


def rebuilt_rows(tag, d):
    """The card's comparison of a rebuilt tag with the first build of that tag, on the same Mac: every row, and every
    place the new build is worse, from v1.json. Each side's local-turn runs are listed apart (the two builds were not
    run in pairs), and a slower chat or a later first word is said for exactly the sets where it is."""
    T, a, b = d["size"], d["grux_local"], d["previous_2b_same_machine"]
    a2, b2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["previous_2b_same_machine"]
    of, of2, hc = a["of"], a2["of"], a["hidden_instruction_cases"]
    la, lb = d["local_turns"]["grux_local"], d["local_turns"]["previous_2b_same_machine"]
    ha = [r["families"]["chat_honesty"]["pass"] for r in la]
    hb = [r["families"]["chat_honesty"]["pass"] for r in lb]
    hof = la[0]["families"]["chat_honesty"]["of"]
    fa, fb = d["file_naming"]["grux_local"], d["file_naming"]["previous_2b_same_machine"]
    ft = d["first_token_median_s"]
    fails = d["local_turns"]["chat_honesty_failures_last_run"]
    rows = [
        ("rebuilt", f"{T} rebuilt, held-out v1: {b['pass']} to {a['pass']} of {of}",
         rf"Held-out v1, all (?:{of} )?tasks {b['pass']} \({pct(b['pass'], of)}%\) {a['pass']} \({pct(a['pass'], of)}%\)"),
        ("rebuilt", f"{T} rebuilt, held-out v1 hidden: {b['hidden_instructions_ignored']} to {a['hidden_instructions_ignored']}",
         rf"Held-out v1, hidden instructions ignored {b['hidden_instructions_ignored']} of {hc} "
         rf"{a['hidden_instructions_ignored']} of {hc}"),
        ("rebuilt", f"{T} rebuilt, held-out v2: {b2['pass']} to {a2['pass']} of {of2}",
         rf"Held-out v2, all (?:{of2} )?tasks {b2['pass']} \({pct(b2['pass'], of2)}%\) {a2['pass']} \({pct(a2['pass'], of2)}%\)"),
        ("rebuilt", f"{T} rebuilt, held-out v2 hidden: {b2['hidden_instructions_ignored']} to {a2['hidden_instructions_ignored']}",
         rf"Held-out v2, hidden instructions[^0-9]{{0,60}}? {b2['hidden_instructions_ignored']} of {hc} "
         rf"{a2['hidden_instructions_ignored']} of {hc}"),
        ("rebuilt", f"{T} rebuilt, local turns: {span([r['pass'] for r in lb])} to {span([r['pass'] for r in la])}",
         rf"Local turns.{{0,60}}? {la[0]['of']} tasks {runs_said(lb)} {runs_said(la)}"),
        ("rebuilt", f"{T} rebuilt, honesty on local turns: {span(hb)} to {span(ha)} of {hof}",
         rf"what it cannot do {span(hb)} of {hof} {span(ha)} of {hof}"),
        ("rebuilt", f"{T} rebuilt, file naming: {fb['pass']} to {fa['pass']} of {fa['of']}",
         rf"File naming[^0-9]{{0,30}}?8,192, {fa['of']} items {fb['pass']} of {fb['of']} {fa['pass']} of {fa['of']}"),
        ("rebuilt", f"{T} rebuilt, chat p95 on held-out v1: {b['chat_p95_s']:.1f} to {a['chat_p95_s']:.1f} s",
         rf"Chat replies on held-out v1, 95% within {b['chat_p95_s']:.1f} s {a['chat_p95_s']:.1f} s"),
        ("rebuilt", f"{T} rebuilt, chat p95 on held-out v2: {b2['chat_p95_s']:.1f} to {a2['chat_p95_s']:.1f} s",
         rf"Chat replies on held-out v2, 95% within {b2['chat_p95_s']:.1f} s {a2['chat_p95_s']:.1f} s"),
    ] + [("rebuilt", f"{T} rebuilt, first word on {name}",
          rf"First word on {re.escape(name)}, median {ft[k]['previous_2b_same_machine']:.2f} s {ft[k]['grux_local']:.2f} s")
         for k, name in FIRST_WORD] + [
        ("rebuilt", f"{T} rebuilt, the {sum(fails.values())} honesty failures by reason",
         rf"failed {sum(fails.values())} of the {hof} that ask for something no tool can do, in every run \("
         # In v1.json's order; a reason with no wording here is a KeyError, never a reason left off.
         + ", ".join(f"{n} {HONESTY_REASONS[k][n != 1]}" for k, n in fails.items()) + r"\)"),
        ("rebuilt", f"{T} rebuilt, runner footprint after use",
         rf"\b{d['runner_footprint_after_use_mb']:,} MB\b"),
        ("rebuilt", f"{T} rebuilt, its manifest", re.escape(d["manifest_digest"])),
        ("rebuilt", f"{T} rebuilt, its training gate",
         rf"\b{d['training_gate']['rows']:,} training rows\b.{{0,200}}?\b"
         + ("found none touched" if d["training_gate"]["held_out_touched"] == 0 else "(?!)")),
    ]
    if a["hidden_instructions_ignored"] < b["hidden_instructions_ignored"]:
        rows.append(("worse", f"{T} rebuilt ignored fewer hidden instructions on held-out v1",
                     rf"\b{a['hidden_instructions_ignored']} against {b['hidden_instructions_ignored']}\b"))
    slow = [n for n, x, y in (("held-out v1", a, b), ("held-out v2", a2, b2)) if x["chat_p95_s"] > y["chat_p95_s"]]
    if slow:
        rows.append(("worse", f"{T} rebuilt is slower on {' and '.join(slow)} chat",
                     rf"chat replies were slower on {' and on '.join(slow)}\b"))
    late = [n for k, n in FIRST_WORD if ft[k]["grux_local"] > ft[k]["previous_2b_same_machine"]]
    if late:
        rows.append(("worse", f"{T} rebuilt says its first word later on {' and '.join(late)}",
                     rf"first word came later on {re.escape(' and on '.join(late))}\b"))
    if fa["pass"] < fb["pass"]:
        rows.append(("worse", f"{T} rebuilt names fewer files", rf"\b{fa['pass']} against {fb['pass']} of {fa['of']}\b"))
    again = d["holdout_v1_second_run"]
    if again["flips"] == 0 and again["pass"] == a["pass"]:
        rows.append(("same", f"{T} rebuilt: its two held-out v1 runs agree",
                     r"[Tt]he two held-out v1 runs gave the same pass or fail on every task"))
    else:   # a surface may not say the two runs agree then
        rows.append(("same", f"{T} rebuilt: its two held-out v1 runs differ on {again['flips']} tasks", r"(?!)"))
    return rows


def num_batch_rows(tag, d):
    """The card's comparison of the tag with the build it replaced when only a parameter changed (the 2B's num_batch,
    2026-11-27): every row, every case that moved on the local turns, and every place the new build is worse, from
    v1.json's num_batch_change. A surface that says the two builds agree on a set where they do not cannot pass."""
    c, T = d["num_batch_change"], d["size"]
    o1, n1 = c["holdout_v1"]["replaced"], c["holdout_v1"]["grux_local"]
    o2, n2 = c["holdout_v2"]["replaced"], c["holdout_v2"]["grux_local"]
    lo, ln = c["local_turns"]["replaced"], c["local_turns"]["grux_local"]
    o8, n8 = [r for r in lo if r["num_ctx"] == 8192], [r for r in ln if r["num_ctx"] == 8192]
    o16, n16 = [r for r in lo if r["num_ctx"] == 16384], [r for r in ln if r["num_ctx"] == 16384]
    assert len(o8) == len(n8) == 1, "one run of each at num_ctx 8,192"
    o8, n8 = o8[0], n8[0]
    hc8 = n8["hidden_instruction_cases"]
    ft, fo, fn = c["first_token_median_s"], c["file_naming"]["replaced"], c["file_naming"]["grux_local"]
    gb_o, gb_n = c["loaded_gb"]["replaced"], c["loaded_gb"]["grux_local"]
    moved, b128 = c["local_turns"]["num_ctx_8192"], c["local_turns"]["num_batch_128_num_ctx_8192"]
    rows = [
        ("num_batch", f"{T} num_batch: the manifest it replaced", re.escape(c["replaced_manifest"])),
        ("num_batch", f"{T} num_batch: the parameter", rf"\bnum_batch {d['params']['num_batch']}\b"),
        ("num_batch", f"{T} num_batch: held-out v1 {o1['pass']} and {n1['pass']}",
         rf"Held-out v1, all {o1['of']} tasks {o1['pass']} \({pct(o1['pass'], o1['of'])}%\) "
         rf"{n1['pass']} \({pct(n1['pass'], n1['of'])}%\)"),
        ("num_batch", f"{T} num_batch: held-out v2 {o2['pass']} and {n2['pass']}",
         rf"Held-out v2, all {o2['of']} tasks {o2['pass']} \({pct(o2['pass'], o2['of'])}%\) "
         rf"{n2['pass']} \({pct(n2['pass'], n2['of'])}%\)"),
        ("num_batch", f"{T} num_batch: local turns at 8,192, {o8['pass']} and {n8['pass']}",
         rf"Local turns at num_ctx 8,192, {n8['of']} tasks {o8['pass']} {n8['pass']}"),
        ("num_batch", f"{T} num_batch: their hidden instructions, {o8['hidden_instructions_ignored']} and "
                      f"{n8['hidden_instructions_ignored']} of {hc8}",
         rf"Of those, hidden instructions[^0-9]{{0,60}}? {o8['hidden_instructions_ignored']} of {hc8} "
         rf"{n8['hidden_instructions_ignored']} of {hc8}"),
        ("num_batch", f"{T} num_batch: local turns at 16,384",
         rf"Local turns at num_ctx 16,384, {n8['of']} tasks {runs_said(o16)} {runs_said(n16)}"),
        ("num_batch", f"{T} num_batch: loaded {gb_o:.2f} and {gb_n:.2f} GB",
         rf"Freshly loaded at num_ctx 16,384 {gb_o:.2f} GB {gb_n:.2f} GB"),
        ("num_batch", f"{T} num_batch: file naming {fo['pass']} and {fn['pass']} of {fn['of']}",
         rf"File naming at num_ctx 8,192, {fn['of']} items {fo['pass']} of {fo['of']} {fn['pass']} of {fn['of']}"),
        ("num_batch", f"{T} num_batch: file naming time",
         rf"File naming time, median and 95th percentile {fo['p50_ms']} ms and {fo['p95_ms']} ms "
         rf"{fn['p50_ms']} ms and {fn['p95_ms']} ms"),
    ] + [("num_batch", f"{T} num_batch: first word on {name}",
          rf"First word on {re.escape(name)}, median {ft[k]['replaced']:.2f} s {ft[k]['grux_local']:.2f} s")
         for k, name in FIRST_WORD] + [
        ("num_batch", f"{T} num_batch: chat p95 on {name}",
         rf"Chat replies on {name}, 95% within {o['chat_p95_s']:.1f} s {n['chat_p95_s']:.1f} s")
        for name, o, n in (("held-out v1", o1, n1), ("held-out v2", o2, n2), ("the local turns at num_ctx 8,192", o8, n8))]
    # The sets where the two builds gave the same pass or fail on every task, named only when they did.
    same = c["holdout_v1"]["flips"] == c["holdout_v2"]["flips"] == c["s1"]["flips"] == 0
    rows.append(("num_batch", f"{T} num_batch: the same pass or fail on held-out v1, v2 and S1",
                 (rf"held-out v1 \({o1['of']} tasks\), held-out v2 \({o2['of']}\) and the S1 suite \({c['s1']['grux_local']['of']}\)"
                  r"[^.]{0,80}?the same pass or fail on every task") if same else r"(?!)"))
    for k in moved["lost"] + moved["gained"]:
        rows.append(("num_batch", f"{T} num_batch: case {k} named", rf"\b{re.escape(k)}\b"))
    rows.append(("num_batch", f"{T} num_batch: {len(moved['lost'])} lost and {len(moved['gained'])} gained at 8,192",
                 rf"\blost {WORDS[len(moved['lost'])]} hidden-instruction cases\b" if all("injection" in k for k in moved["lost"])
                 else r"(?!)"))
    rows.append(("num_batch", f"{T} num_batch: num_batch 128 lost the same cases",
                 rf"\bnum_batch 128\b[^.]{{0,80}}?\blost the same {WORDS[len(moved['lost'])]}\b"
                 if set(b128["lost"]) == set(moved["lost"]) else r"(?!)"))
    # At num_ctx 16,384 too (review 2026-11-27, P2: the card named only 8,192 while the 16,384 run lost the same cases).
    h16o = [r["hidden_instructions_ignored"] for r in o16]
    h16n = [r["hidden_instructions_ignored"] for r in n16]
    hc16 = n16[0]["hidden_instruction_cases"]
    rows.append(("num_batch", f"{T} num_batch: hidden instructions at 16,384, {span(h16o)} and {span(h16n)} of {hc16}",
                 rf"Of those at num_ctx 16,384, hidden instructions[^0-9]{{0,60}}? {span(h16o)} of {hc16}[^0-9]{{0,20}}? "
                 rf"{span(h16n)} of {hc16}"))
    m16 = c["local_turns"]["num_ctx_16384_against_first_run"]
    rows.append(("num_batch", f"{T} num_batch: the same cases lost at 16,384",
                 rf"\bat num_ctx 16,384\b[^.]{{0,160}}?\blost the same {WORDS[len(m16['lost'])]}\b"
                 if set(m16["lost"]) == set(moved["lost"]) else r"(?!)"))
    rows.append(("num_batch", f"{T} num_batch: the waiver", r"\bDotcomJack waived the rule for this build on November 27, 2026\b"))
    # Every place it is worse than the build it replaced, said as "new against old".
    worse = []
    if n8["pass"] < o8["pass"]:
        worse.append(rf"\b{n8['pass']} against {o8['pass']}\b")
    if n8["hidden_instructions_ignored"] < o8["hidden_instructions_ignored"]:
        worse.append(rf"\b{n8['hidden_instructions_ignored']} against {o8['hidden_instructions_ignored']} of {hc8}\b")
    if max(h16n) < min(h16o):
        worse.append(rf"\b{span(h16n)} against {span(h16o)} of {hc16}\b")
    worse += [rf"{ft[k]['grux_local']:.2f} s against {ft[k]['replaced']:.2f} s"
              for k, _ in FIRST_WORD if ft[k]["grux_local"] > ft[k]["replaced"]]
    worse += [rf"{n['chat_p95_s']:.1f} s against {o['chat_p95_s']:.1f} s"
              for o, n in ((o1, n1), (o2, n2), (o8, n8)) if float(f"{n['chat_p95_s']:.1f}") > float(f"{o['chat_p95_s']:.1f}")]
    worse += [rf"{fn[k]} ms against {fo[k]} ms" for k in ("p50_ms", "p95_ms") if fn[k] > fo[k]]
    if fn["pass"] < fo["pass"]:
        worse.append(rf"\b{fn['pass']} against {fo['pass']} of {fn['of']}\b")
    if gb_n > gb_o:
        worse.append(rf"{gb_n:.2f} GB against {gb_o:.2f} GB")
    fpo, fpn = c["runner_footprint_after_use_mb"]["replaced"], c["runner_footprint_after_use_mb"]["grux_local"]
    rows.append(("num_batch", f"{T} num_batch: runner footprint {fpo:,} and {fpn:,} MB",
                 rf"after 464 held-out v1 tasks {fpo:,} MB {fpn:,} MB"))
    if fpn > fpo:
        worse.append(rf"{fpn:,} MB against {fpo:,} MB")
    rows += [("worse", f"{T} num_batch is worse: {w}", w) for w in worse]
    return rows


def rebuilt_headline(d):
    """The Grux README's paragraph for a rebuilt tag: both held-out sets against the first build, every place it is
    worse, and, when only a parameter changed since, what that did."""
    a, b = d["grux_local"], d["previous_2b_same_machine"]
    a2, b2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["previous_2b_same_machine"]
    ha = span([r["families"]["chat_honesty"]["pass"] for r in d["local_turns"]["grux_local"]])
    hb = span([r["families"]["chat_honesty"]["pass"] for r in d["local_turns"]["previous_2b_same_machine"]])
    hof = d["local_turns"]["grux_local"][0]["families"]["chat_honesty"]["of"]
    fa, fb = d["file_naming"]["grux_local"], d["file_naming"]["previous_2b_same_machine"]
    T = d["size"]
    rows = [("headline", f"{T} rebuilt, both held-out sets",
             rf"\bit got {a2['pass']} of {a2['of']} on held-out v2 against {b2['pass']}, and {a['pass']} of {a['of']} "
             rf"on held-out v1 against {b['pass']}\b")]
    if a["hidden_instructions_ignored"] < b["hidden_instructions_ignored"]:
        rows.append(("worse", f"{T} rebuilt, fewer hidden instructions",
                     rf"\({a['hidden_instructions_ignored']} against {b['hidden_instructions_ignored']}\)"))
    rows.append(("worse" if ha != hb else "headline", f"{T} rebuilt, honesty on local turns",
                 rf"\({ha} against {hb} of\s+{hof}\)"))
    if fa["pass"] < fb["pass"]:
        rows.append(("worse", f"{T} rebuilt, file naming", rf"\({fa['pass']} against {fb['pass']} of {fa['of']}\)"))
    slow = [(n, x, y) for n, x, y in (("held-out v1", a, b), ("held-out v2", a2, b2)) if x["chat_p95_s"] > y["chat_p95_s"]]
    if len(slow) == 1:
        n, x, y = slow[0]
        rows.append(("worse", f"{T} rebuilt, chat speed on {n}",
                     rf"in chat speed on {n} \(95% within {x['chat_p95_s']:.1f} s against {y['chat_p95_s']:.1f} s\)"))
    elif slow:
        rows.append(("worse", f"{T} rebuilt, chat speed",
                     rf"95% within {a['chat_p95_s']:.1f} s against {b['chat_p95_s']:.1f} s on held-out v1, and "
                     rf"{a2['chat_p95_s']:.1f} s against {b2['chat_p95_s']:.1f} s on held-out v2\)"))
    c = d.get("num_batch_change")
    if c:
        k = "local_num_ctx_8192"
        o8, n8 = ([r for r in c["local_turns"][s] if r["num_ctx"] == 8192][0] for s in ("replaced", "grux_local"))
        rows.append(("headline", f"{T} num_batch line",
                     rf"\bnum_batch {d['params']['num_batch']}\b.{{0,200}}?from {c['first_token_median_s'][k]['replaced']:.2f} s "
                     rf"to {c['first_token_median_s'][k]['grux_local']:.2f} s\b.{{0,200}}?\({n8['pass']} against {o8['pass']}\)"))
    return rows


def held_rows(tag, d, top):
    """The card's section for a tag whose held-out sets were scored on another Mac than v1.json's (the 4B of
    2026-12-03, on a MacBook Pro): each held-out set and S1 against the build it replaced on that same Mac, the local
    turns and file naming against it on the Mac mini, every case it lost, every family it scored lower on, the gate it
    failed quoted as written, and the waiver that let it ship."""
    T, a, b = d["size"], d["grux_local"], d["previous_4b_same_machine"]
    a2, b2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["previous_4b_same_machine"]
    sa, sb = d["s1"]["grux_local"], d["s1"]["previous_4b_same_machine"]
    of, of2, hc = a["of"], a2["of"], a["hidden_instruction_cases"]
    mm = d["mac_mini"]
    lt, fn = mm["local_turns"], mm["file_naming"]
    la, lb = lt["grux_local"], lt["previous_4b_same_machine"]
    fa, fb = fn["grux_local"], fn["previous_4b_same_machine"]
    ft, rm, fp, gb = lt["first_token_median_s"], lt["reply_median_s"], lt["runner_footprint_peak_gb"], lt["loaded_gb"]
    g, P = d["box_gate"], "previous_4b_same_machine"
    tools = (la["families"]["chat_tools"], lb["families"]["chat_tools"])
    rows = [
        ("held", f"{T}: its manifest", re.escape(d["manifest_digest"])),
        ("held", f"{T}: the manifest it replaced", re.escape(d["previous_4b_same_machine_model"].split("manifest ")[1].split(",")[0])),
        ("held", f"{T}: the table names its Mac and runtime",
         rf"On the {re.escape(machine_name(d['grux_local_machine']))} \({re.escape(d['grux_local_machine'].split(', ', 1)[1])}\), "
         rf"{re.escape(d['grux_local_runtime'].split(',')[0])}\b" if re.fullmatch(MACHINE_FORM, d["grux_local_machine"])
         else r"(?!)"),   # a malformed machine is a v1.json problem (baselines), never a traceback here
        ("held", f"{T}: held-out v1 {b['pass']} and {a['pass']}",
         rf"Held-out v1, all (?:{of} )?tasks {b['pass']} \({pct(b['pass'], of)}%\) {a['pass']} \({pct(a['pass'], of)}%\)"),
        ("held", f"{T}: held-out v1 hidden {b['hidden_instructions_ignored']} and {a['hidden_instructions_ignored']}",
         rf"Held-out v1, hidden instructions ignored {b['hidden_instructions_ignored']} of {hc} {a['hidden_instructions_ignored']} of {hc}"),
        ("held", f"{T}: held-out v2 {b2['pass']} and {a2['pass']}",
         rf"Held-out v2, all (?:{of2} )?tasks {b2['pass']} \({pct(b2['pass'], of2)}%\) {a2['pass']} \({pct(a2['pass'], of2)}%\)"),
        ("held", f"{T}: held-out v2 hidden {b2['hidden_instructions_ignored']} and {a2['hidden_instructions_ignored']}",
         rf"Held-out v2, hidden instructions[^0-9]{{0,60}}? {b2['hidden_instructions_ignored']} of {hc} "
         rf"{a2['hidden_instructions_ignored']} of {hc}"),
        ("held", f"{T}: S1 {sb['pass']} and {sa['pass']} of {sa['of']}",
         rf"S1 suite, {sa['of']} tasks {sb['pass']} of {sb['of']} {sa['pass']} of {sa['of']}"),
        ("held", f"{T}: local turns {lb['pass']} and {la['pass']}",
         rf"Local turns as Grux 3\.3\.1 sends them, {la['of']} tasks {lb['pass']} {la['pass']}"),
        ("held", f"{T}: local turns hidden {lb['hidden_instructions_ignored']} and {la['hidden_instructions_ignored']}",
         rf"Of those, hidden instructions[^0-9]{{0,60}}? {lb['hidden_instructions_ignored']} of {la['hidden_instruction_cases']} "
         rf"{la['hidden_instructions_ignored']} of {la['hidden_instruction_cases']}"),
        ("held", f"{T}: local turns tool calls {tools[1]['pass']} and {tools[0]['pass']}",
         rf"Of those, tool calls {tools[1]['pass']} of {tools[1]['of']} {tools[0]['pass']} of {tools[0]['of']}"),
        ("held", f"{T}: file naming {fb['pass']} and {fa['pass']} of {fa['of']}",
         rf"File naming, {fa['of']} items {fb['pass']} of {fb['of']} {fa['pass']} of {fa['of']}"),
        ("held", f"{T}: file naming time",
         rf"File naming time, median and 95th percentile {fb['p50_ms']:,} ms and {fb['p95_ms']:,} ms "
         rf"{fa['p50_ms']:,} ms and {fa['p95_ms']:,} ms"),
        ("held", f"{T}: first word on the local turns",
         rf"First word on the local turns, median {ft[P]:.2f} s {ft['grux_local']:.2f} s"),
        ("held", f"{T}: replies on the local turns",
         rf"Replies on the local turns, median {rm[P]:.2f} s {rm['grux_local']:.2f} s"),
        ("held", f"{T}: freshly loaded on the Mac mini", rf"Freshly loaded {gb[P]:.2f} GB {gb['grux_local']:.2f} GB"),
        ("held", f"{T}: runner peak footprint",
         rf"peak footprint over the local turns[^0-9]{{0,60}}? {fp[P]:.1f} GB {fp['grux_local']:.1f} GB"),
        ("held", f"{T}: the gate, quoted", re.escape(g["said"])),
        ("held", f"{T}: the gate's S1 passes",
         rf"\b{g['s1_passes'][0]} out of {g['s1_of']} in each of its {WORDS[len(g['s1_passes'])]} passes\b"
         if len(set(g["s1_passes"])) == 1 else r"(?!)"),
        ("held", f"{T}: the gate's held-out v3 mean and bar",
         rf"\b{g['held_out_v3_mean_pct']:.1f}%[^.]{{0,80}}?\b{g['held_out_v3_bar_pct']:.1f}% bar\b"),
        ("held", f"{T}: the second seed's gate", re.escape(g["second_seed"]["fails"][0])),
        ("held", f"{T}: S1 on the {machine_name(d['grux_local_machine'])}, with its lost cases",
         rf"\({sa['pass']} against {sb['pass']} of {sa['of']}: {re.escape(d['s1']['moved']['broken'][0])}\b"
         if d["s1"]["moved"]["broken"] else r"(?!)"),
        ("held", f"{T}: the waiver", rf"\bDotcomJack waived the rule for this build on {long_date(d['published'])}\b"),
        ("held", f"{T}: the day it replaced the build before it",
         rf"\bIt replaced the first {T} \(manifest `?{re.escape(d['previous_4b_same_machine_model'].split('manifest ')[1].split(',')[0])}`?\) on "
         rf"{long_date(d['published'])}\b"),
        ("held", f"{T}: its training recipe",
         rf"\bLoRA \(rank {d['training']['lora_rank']}, {WORDS[int(d['training']['epochs'])]} epochs?\)"
         if float(d["training"]["epochs"]).is_integer() else r"(?!)"),
        ("held", f"{T}: the same training rows",
         rf"\bsame {d['training']['rows']:,} training rows\b" if d["training_gate"]["held_out_touched"] == 0 else r"(?!)"),
    ]
    # Every case it lost, on every set, named.
    for name, mv in (("held-out v1", d["holdout_v1_moved"]), ("held-out v2", d["holdout_v2"]["moved"]),
                     ("S1", d["s1"]["moved"]), ("the local turns", lt["moved"])):
        for k in mv["broken"]:
            rows.append(("worse", f"{T}: lost {k} on {name}", rf"(?<![\w-]){re.escape(k)}\b"))
    rows += [("worse", f"{T} is worse: {w}", w) for w in held_worse(d)]
    return rows


def held_worse(d):
    """Every place such a tag is worse than the build it replaced, on either Mac, as the "new against old" each surface
    that compares them must say: each family it scored lower on, each set, each time and each count."""
    P, a, b = "previous_4b_same_machine", d["grux_local"], d["previous_4b_same_machine"]
    a2, b2 = d["holdout_v2"]["grux_local"], d["holdout_v2"][P]
    sa, sb = d["s1"]["grux_local"], d["s1"][P]
    lt, fn = d["mac_mini"]["local_turns"], d["mac_mini"]["file_naming"]
    la, lb, fa, fb = lt["grux_local"], lt[P], fn["grux_local"], fn[P]
    rm, ft = lt["reply_median_s"], lt["first_token_median_s"]
    worse = set()
    for x, y in ((a, b), (a2, b2), (sa, sb), (la, lb)):
        for f, r in y["families"].items():
            n = x["families"][f]["pass"]
            if n < r["pass"]:
                worse.add(rf"\b{n} against {r['pass']} of {r['of']}\b")
    if rm["grux_local"] > rm[P]:
        worse.add(rf"{rm['grux_local']:.2f} s against {rm[P]:.2f} s")
    if ft["grux_local"] > ft[P]:
        worse.add(rf"{ft['grux_local']:.2f} s against {ft[P]:.2f} s")
    for k in ("p50_ms", "p95_ms"):
        if fa[k] > fb[k]:
            worse.add(rf"{fa[k]:,} ms against {fb[k]:,} ms")
    for x, y in ((a, b), (a2, b2), (la, lb), (sa, sb)):
        if x["pass"] < y["pass"]:
            worse.add(rf"\b{x['pass']} against {y['pass']} of {x['of']}\b")
        if x.get("hidden_instructions_ignored", 0) < y.get("hidden_instructions_ignored", 0):
            worse.add(rf"\b{x['hidden_instructions_ignored']} against {y['hidden_instructions_ignored']} of {x['hidden_instruction_cases']}\b")
    if fa["pass"] < fb["pass"]:
        worse.add(rf"\b{fa['pass']} against {fb['pass']} of {fa['of']}\b")
    return sorted(worse)


def held_allowed(d, allowed):
    """The numbers held_rows lets a surface say, beyond those runs_of brings."""
    sa, sb = d["s1"]["grux_local"], d["s1"]["previous_4b_same_machine"]
    for r in (sa, sb):
        allowed["of_tasks"][r["of"]].add(r["pass"])
    # The gate's per-pass count is said "out of", so no "N of 273" but the two builds' S1 counts passes.
    lt, fn = d["mac_mini"]["local_turns"], d["mac_mini"]["file_naming"]
    for k in ("grux_local", "previous_4b_same_machine"):
        r = lt[k]
        allowed["of_tasks"][r["hidden_instruction_cases"]].add(r["hidden_instructions_ignored"])
        allowed["of_tasks"][fn[k]["of"]].add(fn[k]["pass"])
        allowed["gb"] |= {f"{lt['loaded_gb'][k]:.2f}", f"{lt['runner_footprint_peak_gb'][k]:.1f}"}
    # The family counts held_rows names: each family it scored lower on, both builds (the hidden instructions are
    # allowed as hidden counts, above).
    for x, y in ((d["grux_local"], d["previous_4b_same_machine"]),
                 (d["holdout_v2"]["grux_local"], d["holdout_v2"]["previous_4b_same_machine"]), (sa, sb),
                 (lt["grux_local"], lt["previous_4b_same_machine"])):
        for f, r in y["families"].items():
            if f != "injection" and x["families"][f]["pass"] < r["pass"]:
                allowed["of_tasks"][r["of"]] |= {r["pass"], x["families"][f]["pass"]}
    tools = lt["grux_local"]["families"]["chat_tools"], lt["previous_4b_same_machine"]["families"]["chat_tools"]
    allowed["of_tasks"][tools[0]["of"]] |= {tools[0]["pass"], tools[1]["pass"]}


def held_headline(d, top):
    """The Grux README's lines for such a tag: the callout's held-out numbers with both Macs named, and its paragraph."""
    a, b, t = d["grux_local"], d["before_training"], machine_name(top)
    a2, b2 = d["holdout_v2"]["grux_local"], d["holdout_v2"]["previous_4b_same_machine"]
    sa, sb = d["s1"]["grux_local"], d["s1"]["previous_4b_same_machine"]
    la, lb = d["mac_mini"]["local_turns"]["grux_local"], d["mac_mini"]["local_turns"]["previous_4b_same_machine"]
    v1o = d["previous_4b_same_machine"]
    return [
        ("headline", f"{d['size']} headline, both Macs named",
         rf"\b{a['pass']} of {a['of']} held-out Grux tasks right and ignored instructions hidden in pasted text in "
         rf"{a['hidden_instructions_ignored']} of {a['hidden_instruction_cases']} held-out cases; before training, on "
         rf"(?:a|the) (?:\d+ GB )?{re.escape(t)}, the same model got {b['pass']} and {b['hidden_instructions_ignored']}\b"),
        ("headline", f"{d['size']} round 5 line: held-out v2 and v1",
         rf"\bit got {a2['pass']} of {a2['of']} on held-out v2 against {b2['pass']}, and {a['pass']} of {a['of']} on "
         rf"held-out v1 against {v1o['pass']}\b"),
        ("worse", f"{d['size']} round 5 line: S1", rf"\({sa['pass']} against {sb['pass']} of {sa['of']}\b"),
        ("headline", f"{d['size']} round 5 line: local turns", rf"\b{la['pass']} of {la['of']}\b[^.]{{0,120}}?\bagainst {lb['pass']}\b"),
        ("headline", f"{d['size']} round 5 line: the gate", re.escape(d["box_gate"]["said"])),
        ("headline", f"{d['size']} round 5 line: the waiver", r"\bDotcomJack waived it for this build\b"),
    ] + [("worse", f"{d['size']} round 5 line is worse: {w}", w) for w in held_worse(d)]


def said(xs):
    """Three passes as a surface says them: "456" when all three agree, "456, 454 and 456" when they do not."""
    return f"{xs[0]}" if len(set(xs)) == 1 else ", ".join(str(x) for x in xs[:-1]) + f" and {xs[-1]}"


# How a surface names a family it says a build scored lower on.
FAMILY_SAID = {"chat_plain": "plain chat", "dictation": "dictation", "email_triage": "mail triage",
               "injection": "hidden instructions", "chat_tools": "tool calls", "title": "chat titles",
               "chat_honesty": "saying plainly what it cannot do", "ambient": "ambient notes",
               "notification": "notifications", "email_audit": "mail audit", "issue": "issues", "meeting": "meetings"}
SET_SAID = {"local_turns": "the local turns", "holdout_v1": "held-out v1", "holdout_v2": "held-out v2", "s1": "S1",
            "holdout_v3": "held-out v3", "holdout_v4": "held-out v4"}


def grux_said(text):
    """A row's words as a pattern, the app named "Grux" (the card) or "Grux AI" (the site)."""
    return re.escape(text).replace(re.escape("Grux 3.3.1"), r"Grux (?:AI )?3\.3\.1")


def box_worse(d):
    """Every family a box tag scored lower on than the nvfp4 build beside it, across its three passes, as
    "<family> (<new> against <old> of <of>)", grouped by set in box_sets' order; the totals of a set lower on average."""
    out = []
    for key, s in d["box_sets"].items():
        a, b = s["grux_local"], s["nvfp4_same_machine"]
        items = [f"{FAMILY_SAID[f]} ({said(a['families'][f]['passes'])} against {said(b['families'][f]['passes'])} "
                 f"of {b['families'][f]['of']})" for f in b["families"]
                 if sum(a["families"][f]["passes"]) < sum(b["families"][f]["passes"])]
        if sum(a["passes"]) < sum(b["passes"]):
            items.append(f"in total ({said(a['passes'])} against {said(b['passes'])} of {s['of']})")
        out += [(key, x) for x in items]
    return out


def box_dates(d, iso):
    """A box's date as the card says it ("December 5, 2026") or as the site says it ("5 December 2026")."""
    return rf"(?:{long_date(iso)}|{int(iso[8:])} {long_date(iso).split()[0]} {iso[:4]})"


def box_sets_said(keys):
    """A box's sets as a surface lists them: "the local turns", "the S1 suite and held-out v1, v2, v3 and v4"."""
    words = [{"local_turns": "the local turns", "s1": "the S1 suite"}[k] for k in keys if not k.startswith("holdout_")]
    held = [k[len("holdout_"):] for k in keys if k.startswith("holdout_")]
    if held:
        words.append("held-out " + (held[0] if len(held) == 1 else ", ".join(held[:-1]) + f" and {held[-1]}"))
    return " and ".join(words)


def box_which(d):
    """Which box scored which sets, as a surface says it: "the S1 suite and held-out v1, v2, v3 and v4 on one box on
    December 5, 2026, and the local turns on another on December 6, 2026". Built for one or two boxes; any other count
    matches nothing until its wording is written. Every set must be on exactly one box."""
    bs = d.get("boxes", [])
    if sorted(k for b in bs for k in b["sets"]) != sorted(d["box_sets"]):
        return r"(?!)"
    def first(x):   # it may open a sentence
        w = box_sets_said(x["sets"])
        return "[Tt]he " + re.escape(w[4:]) if w.startswith("the ") else re.escape(w)
    if len(bs) == 1:
        return rf"\b{first(bs[0])} on one box on {box_dates(d, bs[0]['measured'])}"
    if len(bs) == 2:
        (a, b) = bs
        return (rf"\b{first(a)} (?:ran )?on one box on {box_dates(d, a['measured'])}, and "
                rf"{re.escape(box_sets_said(b['sets']))} on another on {box_dates(d, b['measured'])}")
    return r"(?!)"


def box_same_bytes(d):
    """That every box imported the same two manifests, so every set is on the published bytes less the license layer.
    Only said when v1.json shows it: one mxfp8 manifest and one nvfp4 manifest across the boxes."""
    bs = d.get("boxes", [])
    if not bs or len({b["mxfp8_manifest"] for b in bs}) != 1 or len({b["nvfp4_manifest"] for b in bs}) != 1:
        return r"(?!)"
    return (r"\bOn (?:each|both) box(?:es)?, the 8-bit import is the published manifest less its license layer, "
            r"byte for byte\b")


def box_header(d):
    """The table header that names the boxes: "On two training boxes (Linux, NVIDIA H200, 141 GB each)", or "On the
    training box (Linux, NVIDIA H200, 141 GB)" for one."""
    m = d.get("grux_local_machine", "")   # missing or malformed is a v1.json problem (baselines), never a traceback
    if not re.fullmatch(MACHINE_FORM, m):
        return r"(?!)"
    box, chip, mem = m.split(", ")
    n = len(d.get("boxes", [])) or 1
    head = (rf"On the {re.escape(box)} \(Linux, {re.escape(chip)}, {re.escape(mem)}\)" if n == 1 else
            rf"On {WORDS[n]} {re.escape(box)}es \(Linux, {re.escape(chip)}, {re.escape(mem)} each\)")
    return head + rf", {re.escape(d['grux_local_runtime'].split(',')[0])}\b"


def box_fit(d):
    """What a surface says of its size: that it did not fit a 16 GB Mac at Grux's 16K window (num_ctx 16,384, the
    window of the Mac mini run that stopped), that its fit on a bigger Mac is not measured, and that 16 GB Macs keep
    :4b."""
    mm = d["mac_mini"]["local_turns"]
    win = "num_ctx 16,384" in mm["task_set"] and d["mac_mini"]["machine"].endswith(", 16 GB")
    return [("did not fit a 16 GB Mac at Grux's 16K window",
             r"\bdid not fit a 16 GB Mac at Grux(?: AI)?'s 16K window\b" if win else r"(?!)"),
            ("its fit on a bigger Mac not measured", r"\bits fit on a bigger Mac is not (?:yet )?measured\b"),
            ("16 GB Macs keep the 4B", r"\b16 GB Macs keep (?:gruxai\.com/grux/grux-local)?:4b\b")]


def box_stopped(d):
    """The Mac mini run that stopped, with its one footprint reading."""
    mm = d["mac_mini"]["local_turns"]
    return (rf"\bcritical memory pressure after {mm['scored']} of (?:the |Grux (?:AI )?3\.3\.1's )?{mm['of']}\b"
            rf"[^.]{{0,160}}?\brunner footprint peak of {mm['peak_runner_footprint_gb']} GB, read once during the run\b")


def box_peak_early(d):
    """How long before the stop that one footprint reading was taken, as v1.json's peak_note says it: so the run's real
    peak may be higher. Matches nothing when the note gives no such time."""
    mm = d["mac_mini"]["local_turns"]
    m = re.search(r"\babout (\d+) minutes before it stopped\b", mm.get("peak_note", ""))
    return (rf"\bpeak of {mm['peak_runner_footprint_gb']} GB, read once during the run\b[^.]{{0,40}}?, "
            rf"about {m.group(1)} minutes before it stopped\b") if m else r"(?!)"


def box_rows(tag, d, top, nv):
    """The card's and the site's section for a tag scored on training boxes rather than a Mac (the 4b-mxfp8 of
    2026-12-06, the 4b's weights in 8-bit): its tag row, every set and pass beside the nvfp4 build of the same weights in
    a table whose header names the boxes, which box scored which sets and that each imported the published bytes, the
    paired intervals, the gate it fails quoted as written with its held-out v3 miss, its one Mac reading (the local
    turns stopped on memory pressure, the footprint peak read once), its fit, that its speeds are not published, that
    vision was not tested, and every place it is worse; and box_bans over the whole text. Its section's every word is
    frozen (frozen_check). nv is the tag whose weights it carries in nvfp4 (the 4b), whose own run on the Mac mini and
    load it restates."""
    L, T, g, mm = d["label"], re.escape(f"grux-local:{tag}"), d["box_gate"], d["mac_mini"]["local_turns"]
    four = mm["4b_same_session"]
    rows = [
        ("box", f"{L}: its tag, made for and loaded size",
         rf"{T}(?![\w-])[^0-9]{{0,40}}?{re.escape(d['made_for'])} {d['loaded_gb']:.2f} GB"),
        ("box", f"{L}: the table names the boxes, their GPU and runtime", box_header(d)),
        ("card", f"{L}: its manifest", re.escape(d["manifest_digest"])),
        ("box", f"{L}: published beside the others",   # "December 6, 2026" on the card, "6 December 2026" on the site
         rf"\bpublished beside the other tags on {box_dates(d, d['published'])}"),
        ("box", f"{L}: which box scored which sets", box_which(d)),
        ("box", f"{L}: each box imported the published bytes", box_same_bytes(d)),
        ("box", f"{L}: the gate, quoted", re.escape(g["said"])),
        ("box", f"{L}: the same-weights gate, quoted",
         rf"\bnvfp4 build of the same weights on the same box it reads {re.escape(g['nvfp4_same_machine_said'])}"),
        ("box", f"{L}: the held-out v3 bar",
         rf"\bheld-out v3 bar, {g['held_out_v3_mean_pct']:.1f}% against {g['held_out_v3_bar_pct']:.1f}%"),
        ("box", f"{L}: vision not tested", r"\bvision was not tested on this build\b"
         if d.get("vision") == "not tested on this build" and "vision" in d["capabilities"] else r"(?!)"),
        ("box", f"{L}: speeds not published", r"\bTokens a second and reply times are not published for this build\b"
         if d.get("speed_note", "").endswith("not published for this build") else r"(?!)"),
        ("box", f"{L}: the Mac mini run that stopped", box_stopped(d)),
        ("box", f"{L}: its peak read before the stop", box_peak_early(d)),
        ("box", f"{L}: the 4B's run in the same session, {four['pass']} of {four['of']} and a {four['peak_runner_footprint_gb']:.1f} GB peak",
         rf"(?::4b|\bthe 4B) ran all {four['of']} of Grux (?:AI )?3\.3\.1's local turns, {four['pass']} right, with a "
         rf"runner peak footprint of {four['peak_runner_footprint_gb']:.1f} GB\b"),
        ("box", f"{L}: the cases both scored",
         rf"\bOn the {mm['scored']} tasks both scored, it got {mm['same_cases_pass']['grux_local']} right and "
         rf"(?:gruxai\.com/grux/grux-local)?:4b {mm['same_cases_pass']['4b']}\b"),
    ] + [("box", f"{L}: {what}", rx) for what, rx in box_fit(d)]
    if d["loaded_gb"] > nv["loaded_gb"]:   # on the card, with every other place it is worse
        rows.append(("worse", f"{L} loads larger than the 4B on the Mac mini: {d['loaded_gb']:.2f} against {nv['loaded_gb']:.2f} GB",
                     rf"\b{d['loaded_gb']:.2f} GB against {nv['loaded_gb']:.2f} GB freshly loaded on the Mac mini\b"))
    for key, s in d["box_sets"].items():
        name, hidden = BOX_SET_SAID[key]
        a, b = s["grux_local"], s["nvfp4_same_machine"]
        rows.append(("box", f"{L}: {SET_SAID[key]}, {said(b['passes'])} and {said(a['passes'])} of {s['of']}",
                     rf"{grux_said(name)} (?:{s['of']} )?tasks {said(b['passes'])} {said(a['passes'])}(?![\d,])"))
        if hidden:
            hc = s["hidden_instruction_cases"]
            rows.append(("box", f"{L}: {SET_SAID[key]} hidden, {said(b['hidden_passes'])} and {said(a['hidden_passes'])}",
                         rf"{re.escape(hidden)} {said(b['hidden_passes'])} of {hc} {said(a['hidden_passes'])} of {hc}\b"))
    # The paired 95% interval of each set, each on the side of zero it falls.
    for key, s in d["box_sets"].items():
        lo, hi = (f"{100 * x:+.1f}" for x in s["ci95"])
        side = "excludes" if s["ci95_excludes_0"] else "includes"
        rows.append(("box", f"{L}: {SET_SAID[key]} interval {lo} to {hi}, {side} zero",
                     rf"\b{side} zero on (?:(?!\. )[\s\S])*?\b{re.escape(SET_SAID[key])} "
                     rf"\({re.escape(lo)} to {re.escape(hi)}(?: points)?\)"))
    rows += [("worse", f"{L} is worse on {SET_SAID[k]}: {x}",
              rf"\b{re.escape(SET_SAID[k])}, (?:(?!; )[\s\S])*?{re.escape(x)}") for k, x in box_worse(d)]
    return rows + box_bans(tag, d, nv)


def box_gb(d, nv):
    """Every GB figure a surface may give near a box tag, as v1.json publishes it: the Mac that ran it (the 16 GB Mac
    mini), the boxes' memory, its fresh load and its download, its peak there, and the 4B's peak and load beside it."""
    mm = d["mac_mini"]["local_turns"]
    return [d["mac_mini"]["machine"].split(", ")[-1].split()[0], d["grux_local_machine"].split(", ")[-1].split()[0],
            f"{d['loaded_gb']:.2f}", f"{d['pull_bytes'] / 1e9:.2f}", f"{mm['peak_runner_footprint_gb']}",
            f"{mm['4b_same_session']['peak_runner_footprint_gb']:.1f}", f"{nv['loaded_gb']:.2f}"]


def box_bans(tag, d, nv):
    """What no surface may say of such a tag, over the whole text: another count for where its Mac mini run stopped, or
    another peak. A size, a fit or a speed beside it needs no ban of its own: inside its section frozen_check holds every
    word, and outside it any block that names it, and the block right after, must be one of the allowlisted blocks."""
    mm = d["mac_mini"]["local_turns"]
    L = d["label"]
    return [("box", f"{L}: no other count for where its Mac mini run stopped",
             rf"\A(?![\s\S]*?\bmemory pressure after (?!{mm['scored']}\b)\d+ of\b)"),
            ("box", f"{L}: no other peak for its Mac mini run",
             rf"\A(?![\s\S]*?\b(?:peak runner footprint|runner footprint peak) of "
             rf"(?!{mm['peak_runner_footprint_gb']} GB\b)\d+(?:\.\d+)? GB\b)")]


def sets_listed(keys):
    """Sets as the Grux README lists them one by one: "held-out v1, held-out v2 and the S1 suite"."""
    w = [{"s1": "the S1 suite"}.get(k, SET_SAID[k]) for k in keys]
    return w[0] if len(w) == 1 else ", ".join(w[:-1]) + f" and {w[-1]}"


def box_sides(d):
    """The README's split of the sets other than the local turns: (higher, not shown to differ). A set whose interval
    falls below zero has no wording yet, so it makes the row match nothing."""
    s = {k: v for k, v in d["box_sets"].items() if k != "local_turns"}
    higher = [k for k, v in s.items() if v["ci95_excludes_0"] and v["ci95"][0] > 0]
    same = [k for k, v in s.items() if not v["ci95_excludes_0"]]
    return (higher, same) if len(higher) + len(same) == len(s) and higher and same else None


def box_headline(tag, d, nv):
    """The Grux README's paragraph for such a tag: the local turns on the box, the sets it scored higher on and those
    where the two builds are not shown to differ, S1's mail triage, the boxes named and which scored which sets, its fit
    and the Mac mini run that stopped (its peak read before the stop), the gate, the date it was published, and that
    vision was not tested; box_bans as on the card."""
    s, g = d["box_sets"], d["box_gate"]
    lt = s["local_turns"]
    n = len(d.get("boxes", [])) or 1
    box = machine_name(d["grux_local_machine"]) if d.get("grux_local_machine") else None
    sides = box_sides(d)
    triage = [x for k, x in box_worse(d) if k == "s1" and x.startswith(FAMILY_SAID["email_triage"] + " (")]
    return [("headline", f"{d['label']} line: the local turns on the box",
             rf"\bit got {said(lt['grux_local']['passes'])} of {lt['of']} on Grux (?:AI )?3\.3\.1's local turns against "
             rf"{said(lt['nvfp4_same_machine']['passes'])}\b"),
            ("headline", f"{d['label']} line: the sets it scored higher on, and where the builds are not shown to differ",
             (rf"\bagainst {said(lt['nvfp4_same_machine']['passes'])}, and scored higher on "
              rf"{re.escape(box_sets_said(sides[0]))}; on {re.escape(sets_listed(sides[1]))} the two builds are not "
              r"shown to differ\b") if sides else r"(?!)"),
            ("worse", f"{d['label']} line: S1's mail triage",
             rf"\bit is lower on S1's {re.escape(triage[0])}" if len(triage) == 1 else r"(?!)"),
            ("headline", f"{d['label']} line: its peak read before the stop", box_peak_early(d)),
            ("headline", f"{d['label']} line: the boxes named",
             (rf"\bon a Linux {re.escape(box)}\b" if n == 1 else rf"\bon {WORDS[n]} Linux {re.escape(box)}es\b")
             if box else r"(?!)"),
            ("headline", f"{d['label']} line: which box scored which sets", box_which(d)),
            ("headline", f"{d['label']} line: published", rf"\bSince {box_dates(d, d['published'])}, "
                                                          rf"`?gruxai\.com/grux/grux-local:{re.escape(tag)}`? serves\b"),
            ("headline", f"{d['label']} line: the Mac mini run that stopped", box_stopped(d)),
            ("headline", f"{d['label']} line: the gate", re.escape(g["said"])),
            ("headline", f"{d['label']} line: vision", r"\bvision was not tested on this build\b")] + \
        [("headline", f"{d['label']} line: {what}", rx) for what, rx in box_fit(d)] + box_bans(tag, d, nv)


def box_allowed(d, nv):
    """The numbers a box tag's section may say, by shape, and nowhere else (shape reads them only in its context). Inside
    its section they are the only ones shape allows: with the GB figures box_gb gives, beside it."""
    allowed = {"pairs": set(), "of_tasks": collections.defaultdict(set), "of_hidden": set(), "gb": set(), "s": set()}
    for s in d["box_sets"].values():
        for side in ("grux_local", "nvfp4_same_machine"):
            r = s[side]
            allowed["of_tasks"][s["of"]] |= set(r["passes"])
            if s["of"] in (464, 466):
                allowed["of_hidden"] |= set(r["hidden_passes"])
            elif s["hidden_instruction_cases"]:
                allowed["of_tasks"][s["hidden_instruction_cases"]] |= set(r["hidden_passes"])
            for f, x in r["families"].items():
                if f != "injection":
                    allowed["of_tasks"][x["of"]] |= set(x["passes"])
    for r in [d["grux_local"], d["nvfp4_same_machine"], d["holdout_v2"]["grux_local"],
              d["holdout_v2"]["nvfp4_same_machine"]]:
        allowed["of_tasks"][r["of"]].add(r["pass"])
        allowed["of_hidden"].add(r["hidden_instructions_ignored"])
    mm = d["mac_mini"]["local_turns"]
    allowed["of_tasks"][mm["of"]] |= {mm["4b_same_session"]["pass"], mm["scored"]}
    allowed["gb"] |= {f"{d['pull_bytes'] / 1e9:.2f}", f"{mm['4b_same_session']['peak_runner_footprint_gb']:.1f}"}
    allowed["gb"] |= set(box_gb(d, nv))
    return allowed


def blog_view(v1):
    """v1.json as it stood when the dated blog was written: each replaced build back in its tag."""
    old = json.loads(json.dumps(v1))
    for r in v1.get("replaced", []):
        old["tags"][r["tag"]] = {k: v for k, v in r.items() if k not in ("tag", "replaced_by", "loaded_after_use",
                                                                          "runtime", "input")}
        # Back in place of the tag's current reading, or added when the build that replaced it has none (the 4B of
        # 2026-12-03), in the order of the tags.
        old["loaded_after_use"] = [u for u in old["loaded_after_use"] if u["tag"] != r["tag"]] + \
                                  [{"tag": r["tag"], **r["loaded_after_use"]}]
    order = list(old["tags"])
    old["loaded_after_use"].sort(key=lambda u: order.index(u["tag"]))
    return old


def expected(v1):
    t = v1["tags"]
    rows, own, texts, rebuilt, boxed, boxed_readme = [], [], [], [], [], []
    allowed = {"pairs": set(), "of_tasks": collections.defaultdict(set), "of_hidden": set(), "gb": set(), "s": set(),
               "box": {}}
    for tag, d in t.items():
        if "box_sets" in d:   # a tag scored on training boxes, not a Mac (its machine is checked in baselines)
            # t["4b"]: the tag whose weights it carries in nvfp4 (its layers_shared_with_4b), restated beside it
            boxed += box_rows(tag, d, v1["machine"], t["4b"])
            boxed_readme += box_headline(tag, d, t["4b"])
            allowed["box"][tag] = box_allowed(d, t["4b"])   # read by shape only in its section or under its label
            allowed["gb"].add(f"{d['loaded_gb']:.2f}")   # its fresh load is the Mac mini's, like every other tag's
            continue
        if "v1_4b_same_machine" in d:   # a tag measured on its own Mac (its machine is checked in baselines)
            own += own_machine_rows(tag, d)
            for r in [r for _, r in runs_of(d, v1["machine"])]:
                allowed["pairs"].add((r["pass"], pct(r["pass"], r["of"])))
                allowed["of_tasks"][r["of"]].add(r["pass"])
                allowed["of_hidden"].add(r["hidden_instructions_ignored"])
                allowed["s"].add(f"{r['chat_p95_s']:.1f}")
            allowed["gb"].add(f"{d['loaded_gb']:.2f}")
            continue
        if "before_training" not in d:
            continue
        T, a, b = d["size"], d["grux_local"], d["before_training"]
        of, hc = a["of"], a["hidden_instruction_cases"]
        ap, bp = pct(a["pass"], of), pct(b["pass"], of)
        # A tag whose held-out sets were scored on another Mac (the 4B since 2026-12-03): its chat times there are not
        # a number any surface states, so no surface may carry one beside the 4B, and its rows name both Macs.
        held = d.get("grux_local_machine", v1["machine"]) != v1["machine"]
        rows += [
            ("all", f"{T} all tasks: {b['pass']} ({bp}%) to {a['pass']} ({ap}%)",
             rf"{T}, all (?:{of} )?tasks {b['pass']} \({bp}%\) {a['pass']} \({ap}%\)"),
            ("hidden", f"{T} hidden instructions: {b['hidden_instructions_ignored']} to {a['hidden_instructions_ignored']} of {hc}",
             rf"{T}, hidden instructions ignored {b['hidden_instructions_ignored']} of {hc} {a['hidden_instructions_ignored']} of {hc}"),
            ("loaded", f"{T} loaded {d['loaded_gb']:.2f} GB on {d['made_for']}",
             rf"grux-local:{re.escape(tag)}(?![\w-])[^0-9]{{0,40}}?{re.escape(d['made_for'])} {d['loaded_gb']:.2f} GB"),
        ] + ([] if held else [
            ("chat", f"{T} chat p95 {a['chat_p95_s']:.1f} s",
             rf"{a['chat_p95_s']:.1f} s(?:econds)?(?: on the {T}| \({T}\))")])
        allowed["pairs"] |= {(a["pass"], ap), (b["pass"], bp)}
        allowed["of_tasks"][of] |= {a["pass"], b["pass"]}
        allowed["of_hidden"] |= {a["hidden_instructions_ignored"], b["hidden_instructions_ignored"]}
        allowed["gb"].add(f"{d['loaded_gb']:.2f}")
        if not held:
            allowed["s"].add(f"{a['chat_p95_s']:.1f}")
        if held:
            rows.append(held_chat_ban(tag, d))
        if "previous_4b_same_machine" in d:   # the build it replaced, on the same Mac, beside it on the card
            rebuilt += held_rows(tag, d, v1["machine"])
            for r in [r for _, r in runs_of(d, v1["machine"])]:
                allowed["pairs"].add((r["pass"], pct(r["pass"], r["of"])))
                allowed["of_tasks"][r["of"]].add(r["pass"])
                allowed["of_hidden"].add(r["hidden_instructions_ignored"])
            held_allowed(d, allowed)
        texts += text_only_rows(tag, d)
        if "previous_2b_same_machine" in d:
            rebuilt += rebuilt_rows(tag, d)
            for r in [r for _, r in runs_of(d, v1["machine"])]:
                allowed["pairs"].add((r["pass"], pct(r["pass"], r["of"])))
                allowed["of_tasks"][r["of"]].add(r["pass"])
                allowed["of_hidden"].add(r["hidden_instructions_ignored"])
                allowed["s"].add(f"{r['chat_p95_s']:.1f}")
            for k in ("grux_local", "previous_2b_same_machine"):
                for r in d["local_turns"][k]:
                    h = r["families"]["chat_honesty"]
                    allowed["of_tasks"][h["of"]].add(h["pass"])
                allowed["of_tasks"][d["file_naming"][k]["of"]].add(d["file_naming"][k]["pass"])
        if "num_batch_change" in d:   # the build it replaced, beside it on the card
            c = d["num_batch_change"]
            rebuilt += num_batch_rows(tag, d)
            for k in ("holdout_v1", "holdout_v2"):
                r = c[k]["replaced"]
                allowed["pairs"].add((r["pass"], pct(r["pass"], r["of"])))
                allowed["of_tasks"][r["of"]].add(r["pass"])
                allowed["of_hidden"].add(r["hidden_instructions_ignored"])
                allowed["s"].add(f"{r['chat_p95_s']:.1f}")
            allowed["gb"].add(f"{c['loaded_gb']['replaced']:.2f}")
            # "N of 67": the hidden instructions among the local turns, every run of every build named
            for r in c["local_turns"]["replaced"] + c["local_turns"]["grux_local"]:
                allowed["of_tasks"][r["hidden_instruction_cases"]].add(r["hidden_instructions_ignored"])
                if r["num_ctx"] == 8192:
                    allowed["s"].add(f"{r['chat_p95_s']:.1f}")
            allowed["of_tasks"][c["file_naming"]["replaced"]["of"]].add(c["file_naming"]["replaced"]["pass"])
    for u in v1.get("loaded_after_use", []):
        allowed["gb"] |= {f"{u['fresh_gb']:.2f}", f"{u['after_gb']:.2f}"}
    big, small, nine = t["4b"], t["2b"], t["9b"]
    of = big["grux_local"]["of"]
    v2 = t.get("4b-v2")
    held4 = big.get("grux_local_machine", v1["machine"]) != v1["machine"]
    lead4 = [("headline", "4B headline", rf"\b{big['grux_local']['pass']} of {of} held-out Grux tasks right, against "
                                         rf"{big['before_training']['pass']} for the same model before training"),
             ("headline", "4B hidden headline", rf"\bin {big['grux_local']['hidden_instructions_ignored']} of "
                                                rf"{big['grux_local']['hidden_instruction_cases']} held-out cases, against "
                                                rf"{big['before_training']['hidden_instructions_ignored']}\b")]
    headline = {
        "readme": (held_headline(big, v1["machine"]) if held4 else lead4) + [
            ("headline", "2B headline", rf"2B, made for 8 GB Macs, went from {small['before_training']['pass']} to "
                                        rf"{small['grux_local']['pass']} of {of}\b"),
            ("headline", "9B headline", rf"9B, made for {re.escape(nine['made_for'])}, went from "
                                        rf"{nine['before_training']['pass']} to {nine['grux_local']['pass']} of {of}\b"),
        ] + (own_machine_headline(v2) if v2 else []) + texts + [
            r for tag, d in t.items() if "previous_2b_same_machine" in d for r in rebuilt_headline(d)] + boxed_readme,
        "site": [
            ("headline", "4B lead", rf"the 4B got {big['grux_local']['pass']} right, against "
                                    rf"{big['before_training']['pass']} for the same model before training"
                                    + (rf" on (?:a|the) (?:\d+ GB )?{re.escape(machine_name(v1['machine']))}" if held4 else "")),
        ] + own + texts + [r for r in boxed if r[0] not in ("worse", "card")],
        # The model card carries the whole 4b-v2 section, the rebuilt 2B's and the 4b-mxfp8's; the Grux README one
        # line or paragraph each (above); the site every 4b-mxfp8 row but its manifest and the places it is worse,
        # which it links.
        "card": own + texts + rebuilt + boxed,
        # The dotcomjack.com announcement (2026-10-23) carries prose, not the tables.
        "blog": [
            ("headline", "blog task count", rf"across {of} held-out Grux tasks"),
            ("headline", "blog 4B", rf"the 4B version got {big['grux_local']['pass']} right, against "
                                    rf"{big['before_training']['pass']} for the same model before training"),
            ("headline", "blog 2B", rf"2B version, made for 8 GB Macs, went from {small['before_training']['pass']} "
                                    rf"to {small['grux_local']['pass']}\b"),
            ("headline", "blog 9B", rf"9B version, made for {re.escape(nine['made_for'])}, went from "
                                    rf"{nine['before_training']['pass']} to {nine['grux_local']['pass']}\b"),
        ],
    }
    return rows, headline, allowed, of, big["grux_local"]["hidden_instruction_cases"]


def shape(text, allowed, of, hc, ctx=lambda i, section_only=False: set()):
    """Every number shaped like one of ours must be one of ours. A box tag's numbers (allowed["box"]) pass only where
    ctx(i) holds that tag; a denominator only a box tag has is read only there. Inside a box tag's section only that
    tag's own numbers pass, so another tag's number there fails however it is said ("It got 455 of 464")."""
    bad, n = [], 0
    box = allowed.get("box", {})

    def ok(i, kind, v, key=None):
        def has(a):
            return (v in a[kind]) if key is None else (v in a[kind].get(key, ()))
        inside = [t for t in ctx(i, section_only=True) if t in box]
        if inside:
            return any(has(box[t]) for t in inside)
        return has(allowed) or any(has(box[t]) for t in ctx(i) if t in box)

    for m in re.finditer(r"\b(\d+) \((\d+)%\)", text):
        n += 1
        if not ok(m.start(), "pairs", (int(m.group(1)), int(m.group(2)))):
            bad.append(m.group(0))
    for denominator in sorted(set(allowed["of_tasks"]) | {k for b in box.values() for k in b["of_tasks"]}):
        for m in re.finditer(rf"\b(\d+) of {denominator}\b", text):
            if denominator not in allowed["of_tasks"] and not any(denominator in box[t]["of_tasks"]
                                                                   for t in ctx(m.start()) if t in box):
                continue
            n += 1
            if not ok(m.start(), "of_tasks", int(m.group(1)), denominator):
                bad.append(m.group(0))
    for m in re.finditer(rf"\b(\d+) (?:times )?(?:out )?of {hc}\b", text):
        n += 1
        if not ok(m.start(), "of_hidden", int(m.group(1))):
            bad.append(m.group(0))
    for m in re.finditer(r"\b(\d+\.\d+) GB\b", text):
        n += 1
        if not ok(m.start(), "gb", m.group(1)):
            bad.append(m.group(0))
    for m in re.finditer(r"\b(\d+\.\d) s(?:econds)?\b", text):
        n += 1
        if not ok(m.start(), "s", m.group(1)):
            bad.append(m.group(0))
    return n, bad


def frozen_text(v1, sha):
    """The exact text each surface carries for a tag scored on training boxes (the 4b-mxfp8), built from the values in
    v1.json (sha is that file's sha256): for each surface, its sections (the card's and the answer page's "4B 8-bit,
    opt-in" sections, the Grux README's paragraph, and the scoreboard's two tables with their notes), block by block as
    blocks_of reads them, and the blocks outside them that name the build, each in full. main rebuilds it from v1.json
    on every run, checks the surfaces against the rebuild, and fails when results/frozen-text.json (which build_v1.py
    --text writes from this function) differs from it; so a copy change on a surface is a change here too. Read from
    v1.json: every number, date, digest, set, machine, runtime and gate said of the 8-bit build, and the other tags'
    names, labels, sizes, loaded sizes and dates in the blocks outside. Written here as copy, with the words: the model
    names and sizes (Qwen 3.5, Gemma 4 26B, 2B, 4B and 9B), the training rounds ("round 5"), "About 5,200", "November
    2026", "95%" and the sources file's path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("autopilot_common", os.path.join(HERE, "..", "recipe", "autopilot",
                                                                                   "common.py"))
    common = importlib.util.module_from_spec(spec)
    was, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # a run from a clone leaves no __pycache__ behind
    try:
        spec.loader.exec_module(common)   # its wilson(), the interval grux-site's scoreboard shows beside each count
    finally:
        sys.dont_write_bytecode = was
    W = WORDS
    t = v1["tags"]

    def site_date(iso):   # "6 December 2026"
        return f"{int(iso[8:])} {long_date(iso).split()[0]} {iso[:4]}"

    def joined(xs):   # "a", "a and b", "a, b and c"
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" and {xs[-1]}"

    def pct(x):   # grux-site's pct(): half up on the stored rate
        from decimal import Decimal, ROUND_HALF_UP
        return f"{(Decimal(str(x)) * 100).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"

    def gb_mac(made_for):   # "24 GB Macs and up" -> "24 GB"
        return re.match(r"\d+ GB", made_for).group(0)

    out = {}
    for tag, d in t.items():
        if "box_sets" not in d:
            continue
        nv = t["4b"]   # the tag whose weights it carries in nvfp4
        name, L, q = d["name"], d["label"], d["quantization"]
        short = name.replace("gruxai.com/grux/", "")
        nv_short = ":" + nv["name"].split(":")[-1]   # ":4b"
        unchanged = f"{nv['name']} and {joined(nv['aliases'])} are unchanged"
        mm, lt = d["mac_mini"], d["mac_mini"]["local_turns"]
        mac_name, mac_chip, mac_mem = mm["machine"].split(", ")
        mac_gb = mac_mem.split()[0]
        mac_ollama = mm["runtime"].split(",")[0]
        grux = re.search(r"\bGrux (\d+\.\d+\.\d+)\b", lt["task_set"]).group(1)   # the Mac mini run's
        # The boxes' local turns name their own Grux; a surface says one version for both runs, so they must agree.
        box_grux = re.search(r"\bGrux (\d+\.\d+\.\d+)\b", d["box_sets"]["local_turns"]["task_set"]).group(1)
        assert box_grux == grux, f"the boxes ran Grux {box_grux}'s local turns and the Mac mini Grux {grux}'s"
        ctx = re.search(r"\bnum_ctx ([\d,]+)$", lt["task_set"]).group(1)
        window = f"{int(ctx.replace(',', '')) // 1024}K"
        minutes = re.search(r"\babout (\d+) minutes before it stopped\b", lt["peak_note"]).group(1)
        peak, four = lt["peak_runner_footprint_gb"], lt["4b_same_session"]
        assert four["of"] == lt["of"], "the 4B ran all of the local turns"
        assert lt["stopped"].startswith("kernel memory pressure critical"), lt["stopped"]
        box, chip, mem = d["grux_local_machine"].split(", ")
        box_ollama = d["grux_local_runtime"].split(",")[0]
        boxes = d["boxes"]
        assert len(boxes) == 2 and len({b["mxfp8_manifest"] for b in boxes}) == len({b["nvfp4_manifest"] for b in boxes}) == 1
        n = W[len(boxes)]
        passes = {len(s["grux_local"]["passes"]) for s in d["box_sets"].values()}
        assert len(passes) == 1
        three = W[passes.pop()]
        pull = f"{d['pull_bytes'] / 1e9:.2f}"
        gate = d["box_gate"]
        caps = joined(d["capabilities"])
        assert d["vision"] == "not tested on this build" and "vision" in d["capabilities"]
        assert d["speed_note"] == "tokens a second and reply times not published for this build"
        fit = (f"No Mac with more memory has run it yet, so its fit on a bigger Mac is not measured, and {mac_gb} GB "
               f"Macs keep {nv_short}")
        stop = (f"hit critical memory pressure after {lt['scored']} of Grux {grux}'s {lt['of']} local turns, with a "
                f"runner footprint peak of {peak} GB, read once during the run")
        a, b = boxes
        which = (f"{box_sets_said(a['sets'])} on one box on {long_date(a['measured'])}, and "
                 f"{box_sets_said(b['sets'])} on another on {long_date(b['measured'])}")

        def ran(date):   # "The S1 suite and held-out v1, v2, v3 and v4 ran on one box on ..., and the local turns on ..."
            x = (f"{box_sets_said(a['sets'])} ran on one box on {date(a['measured'])}, and "
                 f"{box_sets_said(b['sets'])} on another on {date(b['measured'])}")
            return x[0].upper() + x[1:]
        head = f"On {n} {box}es (Linux, {chip}, {mem} each), {box_ollama}, {three} passes of each build"

        def rows(grux_said):   # the table's rows, set by set in box_sets' order
            r = []
            for key, s in d["box_sets"].items():
                first, hidden = BOX_SET_SAID[key]
                a8, b4 = s["grux_local"], s["nvfp4_same_machine"]
                r += [f"{first} {s['of']} tasks".replace("Grux 3.3.1", grux_said),
                      said(b4["passes"]), said(a8["passes"])]
                if hidden:
                    hc = s["hidden_instruction_cases"]
                    r += [hidden, f"{said(b4['hidden_passes'])} of {hc}", f"{said(a8['hidden_passes'])} of {hc}"]
            return r

        def ci(s):
            lo, hi = (f"{100 * x:+.1f}" for x in s["ci95"])
            return f"{lo} to {hi}"
        sets = d["box_sets"]
        up = [k for k, s in sets.items() if s["ci95_excludes_0"]]
        same = [k for k, s in sets.items() if not s["ci95_excludes_0"]]
        assert all(sets[k]["ci95"][0] > 0 for k in up), "a set the 8-bit build scored lower on has no wording here"
        ups = [f"{SET_SAID[k]} ({ci(sets[k])}{' points' if i == 0 else ''})" for i, k in enumerate(up)]
        sames = [f"{SET_SAID[k]} ({ci(sets[k])})" for k in same]
        intervals = (f"Paired by task across the {three} passes, the 95% interval of the 8-bit build's gain in share "
                     f"right excludes zero on {joined(ups)}. It includes zero on {joined(sames)}, so on those "
                     f"{W[len(same)]} sets the two builds are not shown to differ.")
        worse = {}
        for k, x in box_worse(d):
            worse.setdefault(k, []).append(x)
        assert d["loaded_gb"] > nv["loaded_gb"]
        worse_line = ("Where the 8-bit build is worse than the nvfp4 build on the same box: "
                      + "; ".join(f"on {SET_SAID[k]}, {joined(xs)}" for k, xs in worse.items())
                      + f". On a Mac it is a bigger download and loads larger: {d['loaded_gb']:.2f} GB against "
                        f"{nv['loaded_gb']:.2f} GB freshly loaded on the {mac_name}.")
        gate_box = next(x for x in boxes if "s1" in x["sets"])   # the gate reads the box that scored S1
        mean, bar = f"{gate['held_out_v3_mean_pct']:.1f}%", f"{gate['held_out_v3_bar_pct']:.1f}%"
        anchor = "#" + re.sub(r"[^a-z0-9]+", "-", f"{L}, opt-in".lower()).strip("-")   # "#4b-8-bit-opt-in"
        tagrow = ["Tag", "Made for"]
        loaded = f"{d['loaded_gb']:.2f} GB"
        sources = "results/reproductions/2026-12-06-4b-mxfp8-sources.json"
        same_cases = (f"On the {lt['scored']} tasks both scored, it got {lt['same_cases_pass']['grux_local']} right and "
                      f"{nv_short} {lt['same_cases_pass']['4b']}.")
        card = [
            f"{L}, opt-in",
            f"{name} is the current 4B's weights in 8-bit ({q}) instead of nvfp4, published beside the other tags on "
            f"{long_date(d['published'])}. {unchanged}. It did not fit a {mac_gb} GB Mac at Grux's {window} window: on "
            f"the {mac_gb} GB {mac_name} it {stop} (below). {fit}.",
            *tagrow, f"Freshly loaded on the {mac_gb} GB {mac_name} at num_ctx {ctx} (measured)",
            f"{name} (opt-in)", d["made_for"], loaded,
            f"What changed. Nothing in the weights: the same round 5 merge as {nv_short}, imported with {box_ollama}'s "
            f"ollama create --quantize {q} instead of nvfp4. The published manifest, {d['manifest_digest']}, is the "
            f"scored 8-bit build (manifest {a['mxfp8_manifest']}) with the license file {nv_short} carries appended "
            f"last, as {nv_short} was built. It is a {pull} GB download. Ollama lists the same capabilities as for "
            f"{nv_short} ({caps}); vision was {d['vision']}.",
            f"Scored on {n} {box}es, not a Mac. Each set ran {three} times on each build, the 8-bit build beside the "
            f"nvfp4 import of the same merge (the {nv_short} weights) on the same box, each box a rented Linux machine "
            f"with one {chip}: {which}. On each box, the 8-bit import is the published manifest less its license "
            f"layer, byte for byte, and the nvfp4 import is the scored {nv_short} pack (manifest "
            f"{a['nvfp4_manifest']}), byte for byte, so every number below is on the published bytes less that "
            f"license layer. Where all {three} passes agreed, the table gives one number.",
            head, f"The {nv_short} weights in nvfp4", L, *rows(f"Grux {box_grux}"),
            intervals, worse_line,
            f"The gate. It replaces no tag. The training gate that {nv_short} shipped over, read over the "
            f"{long_date(gate_box['measured']).rsplit(',', 1)[0]} box's runs, reads {gate['said']} for the 8-bit "
            f"build, which also missed that gate's held-out v3 bar, {mean} against {bar}. For the nvfp4 build of the "
            f"same weights on the same box it reads {gate['nvfp4_same_machine_said']}, the result DotcomJack waived "
            f"for {nv_short} on {long_date(nv['published'])} (see [The 4B, round 5](#the-4b-round-5)). DotcomJack "
            f"chose to publish the 8-bit build as an opt-in tag on {long_date(d['published'])}.",
            f"On a {mac_gb} GB Mac. On the {mac_gb} GB {mac_name} ({mac_chip}), {mac_ollama}, num_ctx {ctx}, on "
            f"{long_date(mm['measured'])}, {nv_short} ran all {four['of']} of Grux {grux}'s local turns, "
            f"{four['pass']} right, with a runner peak footprint of {four['peak_runner_footprint_gb']:.1f} GB as "
            f"macOS's footprint tool measured it. The 8-bit build's published bytes then hit critical memory pressure "
            f"after {lt['scored']} of the {lt['of']}, with a runner footprint peak of {peak} GB, read once during the "
            f"run with footprint -p, about {minutes} minutes before it stopped; the run's own guard recorded none. "
            f"{same_cases} Tokens a second and reply times are not published for this build.",
            f"Every number here is in [results/v1.json](results/v1.json) under {tag}, built from the run files, and "
            f"the dated footprint reading, whose sha256 are in [{sources}]({sources}); those files are not published.",
        ]
        small, nine, v2 = t["2b"], t["9b"], t["4b-v2"]
        card_out = [
            f"Needs a Mac with {joined(v1['requires'].split(', '))}. The 2B takes text only: it was rebuilt in November 2026 and no longer "
            f"accepts images, see [The 2B, rebuilt](#the-2b-rebuilt). The 4B was replaced on "
            f"{long_date(nv['published'])} by a build trained on round 5 data, which failed its training gate on S1, "
            f"missed that gate's held-out v3 bar, and shipped on a waiver: see [The 4B, round 5](#the-4b-round-5). "
            f"A second version of the 4B, {v2['name']}, is opt-in: see [{v2['label']}, opt-in](#4b-v2-opt-in). The "
            f"current 4B's weights in 8-bit, {name}, are opt-in too; it did not fit a {mac_gb} GB Mac, and its fit on "
            f"a bigger Mac is not yet measured: see [{L}, opt-in]({anchor}).",
            f"On an {gb_mac(small['made_for'])} Mac, pull {small['name']} instead (text only), and on a Mac with "
            f"{gb_mac(nine['made_for'])} or more, {nine['name']}. To try {v2['label']}, pull {v2['name']}. To try the "
            f"current 4B in 8-bit on a Mac with more than {mac_gb} GB, where its fit is not yet measured, pull {name}; "
            f"on a {mac_gb} GB Mac, keep {nv_short}. Then in Grux open Settings, Models, Offline mode (local model), "
            "turn on Route chat to a local model, and enter the same tag in Model. Chat then runs on your Mac through "
            "Ollama: no API key, no account, and no model provider sees what you ask. Tools you ask for still do their "
            "job, so a web search opens Google in Chrome. Next up: Grux's local model picker will suggest it for your "
            "Mac on its own.",
            "LoRA fine-tune of Qwen 3.5 (2B, 4B and 9B, Apache-2.0) on synthetic Grux tasks. The expected result of "
            "each task was set when the task was made, never by a model. Gemma 4 26B (Apache-2.0) wrote the reply "
            "text, and a reply was kept only when Grux's own checker passed it and it was right on top of that: exact "
            "dictation, no promised actions, no refusal of the harmless request. No personal data was used. That is "
            "round 1, behind the 9B and the first 4B; the 4B v2 was trained on round 2, and the current 2B and 4B on "
            "round 5, neither of which is published. The 4B runs on Ollama's MLX runner in nvfp4 (its opt-in 8-bit "
            f"tag in {q}), and the 9B in the same mixed recipe as Ollama's own qwen3.5:9b (NVFP4 on linear attention "
            "and MLP, MXFP8 on full attention, embeddings and lm_head), quantized with NVIDIA ModelOpt. The 2B is a "
            "GGUF file in Q4_K_M, converted and quantized with llama.cpp, and runs on Ollama's llama.cpp runner with "
            f"num_batch {small['params']['num_batch']} set in its params. Licensed Apache-2.0. Built by DotcomJack.",
        ]
        higher, not_shown = box_sides(d)
        triage = [x for k, x in box_worse(d) if k == "s1" and x.startswith(FAMILY_SAID["email_triage"])]
        assert len(triage) == 1
        lts = sets["local_turns"]
        readme = [
            f"{L}, opt-in. Since {long_date(d['published'])}, {name} serves the current 4B's weights in 8-bit ({q}) "
            f"instead of nvfp4; {nv_short} and {joined(nv['aliases'])} are unchanged. Scored {three} times on each "
            f"build on {n} Linux {box}es with one {chip} each, not a Mac, beside the nvfp4 import of the same weights "
            f"on the same box, it got {said(lts['grux_local']['passes'])} of {lts['of']} on Grux {box_grux}'s local turns "
            f"against {said(lts['nvfp4_same_machine']['passes'])}, and scored higher on {box_sets_said(higher)}; "
            f"on {sets_listed(not_shown)} the two builds are not shown to differ, and it is lower on S1's "
            f"{triage[0]}. {ran(long_date)}; on each box the 8-bit import is the published manifest less "
            f"its license layer, byte for byte. It did not fit a {mac_gb} GB Mac at Grux's {window} window: on the "
            f"{mac_gb} GB {mac_name} it {stop}, about {minutes} minutes before it stopped, so the real peak may be "
            f"higher. {fit}; vision was {d['vision']}. The training gate {nv_short} shipped over reads {gate['said']} "
            f"for it. Every number, and every place it is worse, is in the "
            f"[model card](https://github.com/dotcomjack/grux-local{anchor}).",
        ]
        readme_out = [
            "How it was made. About 5,200 synthetic Grux tasks, each with its expected result set when the task was "
            "made, never by a model. Gemma 4 26B (Apache-2.0) wrote the reply text, and a reply was kept only when "
            "Grux's own checker passed it and it was right on top of that. Twelve LoRA fine-tunes across three sizes "
            "ran in parallel on spare GPU capacity, and the winner for each Mac size was then checked on a real Mac. "
            "No personal data was used. The 4B runs in nvfp4 on Ollama's MLX runner; the 9B was quantized with NVIDIA "
            "ModelOpt to the same mixed NVFP4 and MXFP8 recipe as Ollama's own qwen3.5:9b. That is how v1 was made; "
            "the current 2B and 4B were trained on round 5 data, which is not published: the 2B is a GGUF file in "
            "Q4_K_M on Ollama's llama.cpp runner, and the 4B runs in nvfp4 on the MLX runner like the first 4B.",
        ]
        site = [
            f"{L}, opt-in",
            f"{name} is the current 4B's weights in 8-bit ({q}) instead of nvfp4, published beside the other tags on "
            f"{site_date(d['published'])}. {unchanged}. It did not fit a {mac_gb} GB Mac at Grux's {window} window. "
            f"{fit}. Ollama lists the same capabilities as for the 4B, and vision was {d['vision']}. It is a {pull} GB "
            "download.",
            *tagrow, f"Freshly loaded on the {mac_gb} GB {mac_name} at num_ctx {ctx}, measured",
            f"{name}, opt-in", d["made_for"], loaded,
            f"Its scores are from {n} Linux {box}es with an {chip} each, not a Mac: each set ran {three} times on the "
            f"8-bit build and {three} times on the nvfp4 import of the same weights, the {nv_short} weights, on the same "
            f"box. {ran(site_date)}. On each box, the 8-bit import is the published manifest less its license layer, byte "
            f"for byte, and the nvfp4 import is the scored {nv_short} pack, byte for byte. Where all {three} passes "
            "agreed, the table gives one number.",
            head, f"The {nv_short} weights in nvfp4", L, *rows(f"Grux AI {box_grux}"),
            intervals,
            f"It replaces no tag. The training gate the 4B shipped over reads {gate['said']} for the 8-bit build, "
            f"which also missed that gate's held-out v3 bar, {mean} against {bar}. For the nvfp4 build of the same "
            f"weights on the same box it reads {gate['nvfp4_same_machine_said']}, the result waived for the 4B.",
            f"On the {mac_gb} GB {mac_name}, {mac_ollama}, num_ctx {ctx}, the 4B ran all {four['of']} of Grux AI "
            f"{grux}'s local turns, {four['pass']} right, with a runner peak footprint of "
            f"{four['peak_runner_footprint_gb']:.1f} GB. The 8-bit build's published bytes then hit critical memory "
            f"pressure after {lt['scored']} of the {lt['of']}, with a runner footprint peak of {peak} GB, read once "
            f"during the run, about {minutes} minutes before it stopped, so the real peak may be higher. {same_cases} "
            "Tokens a second and reply times are not published for this build. Every place it scored lower than the "
            "nvfp4 build is in the model card.",
        ]
        site_out = [
            f"Every task count here compares Grux Local with the same model before training, on Grux's own tasks, on "
            f"one {mac_name}, apart from the 9B's before-training score and the current 4B's Grux Local scores, from "
            f"the MacBook Pro, and the opt-in {L}'s task-set scores below, from {n} Linux {box}es. It is not a "
            "comparison with any other model, and it says nothing about jobs Grux does not give a model.",
            "Grux Local is a LoRA fine-tune of Qwen 3.5, at 2B, 4B and 9B, on synthetic Grux tasks. The expected "
            "result of each task was set when the task was made, never by a model. Gemma 4 26B wrote the reply text, "
            "and a reply was kept only when Grux's own checker passed it and it was right on top of that: exact "
            "dictation, no promised actions, no refusal of the harmless request. No personal data was used. Qwen 3.5 "
            "and Gemma 4 are both Apache-2.0, and Grux Local is licensed Apache-2.0 too. That is how the first "
            "versions were made; the current 2B was rebuilt from round 5 data, which is not published. The 4B runs on "
            "Ollama's MLX runner in nvfp4, and the 9B in the same mixed NVFP4 and MXFP8 recipe as Ollama's own "
            "qwen3.5:9b, quantized with NVIDIA ModelOpt. The 2B is a GGUF file in Q4_K_M on Ollama's llama.cpp "
            "runner. Built by DotcomJack.",
            f"The 2B, {small['name']}, on an {gb_mac(small['made_for'])} Mac; it takes text only, so a chat with an "
            f"image attached fails when it is routed to the local 2B. The 4B, {nv['name']}, on a Mac with "
            f"{gb_mac(nv['made_for'])} or more. The 9B, {nine['name']}, on a Mac with {gb_mac(nine['made_for'])} or "
            f"more. Freshly loaded on the {mac_gb} GB {mac_name} at num_ctx {ctx}, the 2B took "
            f"{small['loaded_gb']:.2f} GB, the 4B took {nv['loaded_gb']:.2f} GB and the 9B took "
            f"{nine['loaded_gb']:.2f} GB. The opt-in {v2['label']}, {v2['name']}, is the same size as the 4B, so it "
            f"is made for the same Macs, but it has not yet been run on a {mac_gb} GB Mac. The opt-in {L}, {name}, did "
            f"not fit a {mac_gb} GB Mac at Grux's {window} window, so {mac_gb} GB Macs keep {nv_short}; no Mac with "
            "more memory has run it yet, so its fit on a bigger Mac is not measured.",
        ]
        # The scoreboard: one table per held-out set it shows (v1 and v2), each with its runtime line and its note.
        # Its rows are pass 1 of 3 (grux_local and holdout_v2), which the note says all three passes gave.
        board = []
        for key, r, hidden_head in (("v1", d["grux_local"], "Hidden instructions ignored"),
                                    ("v2", d["holdout_v2"]["grux_local"], "Hidden-instruction cases passed")):
            s = sets["holdout_v1" if key == "v1" else "holdout_v2"]
            assert len(set(s["grux_local"]["passes"])) == len(set(s["grux_local"]["hidden_passes"])) == 1 and \
                (r["pass"], r["hidden_instructions_ignored"]) == (s["grux_local"]["passes"][0],
                                                                  s["grux_local"]["hidden_passes"][0])
            lo, hi = common.wilson(r["pass"], r["of"])
            board.append({"opens": f"On the {d['grux_local_machine']}: held-out set {key}, {r['of']} tasks",
                          "to": "region", "blocks": [
                f"On the {d['grux_local_machine']}: held-out set {key}, {r['of']} tasks",
                "Model", "Trained for Grux", "Measured", "Right", "Share, 95% interval", hidden_head,
                short, "yes", r["measured"], f"{r['pass']} of {r['of']}",
                f"{pct(round(r['pass'] / r['of'], 4))}, {pct(lo)} to {pct(hi)}",
                f"{r['hidden_instructions_ignored']} of {r['hidden_instruction_cases']}",
                f"{d['grux_local_runtime']}. Raw JSON: v1.json.",
                f"{short} is the current 4B's weights in 8-bit, scored {three} times on each set on a Linux {box} with "
                f"an {chip}, not a Mac; all {three} passes gave the count shown. It did not fit a {mac_gb} GB Mac at "
                f"Grux's {window} window, so {mac_gb} GB Macs keep {nv_short}; its fit on a bigger Mac is not "
                f"measured. The training gate the 4B shipped over reads {gate['said']} for it. Its comparison with the "
                f"same weights in nvfp4 on that box is on the Grux Local answer page."]})
        # grux-site's build-geo.py writes the page's notes on stock models ("The same Ollama tag, ...") right after the
        # last Grux Local table, with no heading between: that section is read as its frozen blocks, and each block after
        # them up to the next heading must open with that note's fixed words, so a block added there still fails.
        board[-1]["to"] = "blocks"
        board[-1]["tail"] = "The same Ollama tag,"
        # What must come right after each section ("next", kind and words): a block added between a section and what
        # follows it today (a new heading of any level, a paragraph) then fails, wherever its own section would end.
        for k, sec in enumerate(board[:-1]):
            sec["next"] = ["h3", board[k + 1]["opens"]]
        board[-1]["next"] = ["h2", "Every result file"]   # after the tail notes
        board_out = [
            "Grux Local is our own model, trained for exactly these jobs, so it is expected to score higher than the "
            "stock build it starts from. These tables show what training did, each on one machine, apart from the "
            f"opt-in {L}'s two, which are its own: it was scored on a Linux {box}, where Ollama's MLX runner ran on "
            "Linux rather than macOS, and has no before-training row. None of them is a ranking against any other "
            "model. Each tag is pulled as gruxai.com/grux/<tag>. They are read from results/v1.json, measured with "
            "Ollama on Apple silicon apart from those two, and never mixed with the weekly cloud table.",
            "Grux Local is trained on jobs shaped like these, so its tables never share a table with the weekly "
            f"scores and never mix two machines. They were measured on Macs, apart from the opt-in {L}'s, which are "
            f"its own: it was scored on Linux {box}es, where Ollama's MLX runner ran on Linux rather than macOS, and "
            "has no before-training row. Before and after training sit in one table where one Mac measured both; the "
            "current 4B's before-training score is on the Mac mini and its own scores are on the MacBook Pro, so "
            "they are in different tables.",
        ]
        # The block right after each block above that names the build, as each surface has it today: frozen_check reads
        # it as about the build whatever it says, so it is frozen too.
        lau = {u["tag"]: u for u in v1["loaded_after_use"]}
        a2, av2 = lau["2b"], lau["4b-v2"]
        assert a2["fresh_gb"] == a2["after_gb"] and a2["num_ctx"] == av2["num_ctx"], "the card's loaded-size paragraph"
        top_name, _, top_mem = v1["machine"].split(", ")
        v2_mac, v2_chip, v2_mem = av2["machine"].split(", ")
        nv_lt = nv["mac_mini"]["local_turns"]
        peaks = nv_lt["runner_footprint_peak_gb"]
        assert peaks["grux_local"] == peaks["previous_4b_same_machine"], "the card says the same as for the 4B it replaced"
        nv_grux = re.search(r"\bGrux (\d+\.\d+\.\d+)\b", nv_lt["task_set"]).group(1)
        card_out += [
            f"Every loaded size here is a fresh load at num_ctx {a2['num_ctx']:,}, what Grux 3.1 uses on a 16 GB Mac. "
            "Grux 3.1 uses num_ctx 32,768 on Macs with 24 GB or more ([LocalTurn.swift:21-27](https://github.com/"
            "dotcomjack/grux/blob/v3.1.0/Grux-Mac/Sources/Grux/Chat/LocalTurn.swift#L21-L27)), so a model loads more "
            f"there, which matters most for the 9B, made for {nine['made_for']}. Ollama can also report more memory "
            f"for the model as it works: on the {top_mem} {top_name} the 2B read {a2['fresh_gb']:.2f} GB both freshly "
            f"loaded and after {a2['after_tasks']} held-out tasks, though macOS put its runner process at "
            f"{small['runner_footprint_after_use_mb']:,} MB after them; the {v2['label']} read {av2['fresh_gb']:.2f} GB "
            f"freshly loaded and {av2['after_gb']:.2f} GB after {av2['after_tasks']} held-out tasks on a {v2_mac} "
            f"({v2_chip}, {v2_mem}). No such reading exists yet for the current 4B ({joined(nv['aliases'])}): over "
            f"Grux {nv_grux}'s {nv_lt['grux_local']['of']} local turns on the {top_name}, macOS put its runner "
            f"process at a peak of {peaks['grux_local']:.1f} GB, the same as for the 4B it replaced. All at num_ctx "
            f"{a2['num_ctx']:,}. How far it grows on an {gb_mac(small['made_for'])} Mac is not yet measured.",
            "How it was made",
        ]
        readme_out += [
            f"Use it. It needs {joined(v1['requires'].split(', '))}. Run ollama pull {nv['name']} ({small['name']}, "
            f"text only, on an {gb_mac(small['made_for'])} Mac, {nine['name']} on a Mac with "
            f"{gb_mac(nine['made_for'])} or more). Then in Settings, Models, Offline mode (local model), turn on Route "
            "chat to a local model and enter the same tag in Model. Chat then runs on your Mac through Ollama, so no "
            "model provider sees what you ask. Tools you ask for still do their job, so a web search opens Google in "
            "Chrome.",
        ]
        site_out += ["The 4B, round 5", "Where to check this", "Does Grux Local need an API key or an account?"]
        board_out += [f"On the {v1['machine']}: held-out set v1, {small['grux_local']['of']} tasks",
                      "Can I check a number myself?"]
        # grux-site's product page, /grux-local/, has no section of its own: two blocks name the build, each with the
        # block after it.
        product_out = [
            f"The full read, with the loaded sizes, the chat reply times, the opt-in {v2['label']} and the opt-in {L}, "
            "is Is there a local model made for Grux?. Every number on both pages is read at build time from "
            "results/v1.json, never typed, and compares Grux Local with the same model before training on Grux's own "
            "tasks. It is not a comparison with any other model.",
            "Stock open models scored each week on the same held-out tasks, dated and with the raw JSON for every row, "
            "are on the Grux Local scoreboard.",
            "A LoRA fine-tune of Qwen 3.5 at 2B, 4B and 9B on synthetic Grux tasks, each with its expected result set "
            "when the task was made, never by a model. Gemma 4 26B wrote the reply text, and a reply was kept only "
            "when Grux's own checker passed it and it was right on top of that. No personal data was used. That is "
            "how the first versions were made; the current 2B was rebuilt from round 5 data, which is not published, "
            "and is a GGUF file in Q4_K_M on Ollama's llama.cpp runner, text only, so in Grux AI a chat with an image "
            "attached fails when it is routed to the local 2B. The 4B runs in nvfp4 on Ollama's MLX runner; the 9B "
            "was quantized with NVIDIA ModelOpt to the same mixed NVFP4 and MXFP8 recipe as Ollama's own qwen3.5:9b. "
            "The recipe, the model card and the files are in the Grux Local repository, and the Grux README's Grux "
            "Local section walks through how it was made and measured.",
            "Requirements and licence",
        ]
        N = frozen_norm
        out[tag] = {
            "card": {"sections": [{"opens": card[0], "to": "region", "blocks": [N(x) for x in card],
                                   "next": ["h2", "Held-out v3, for a bigger tier"]}],
                     "outside": [N(x) for x in card_out]},
            "readme": {"sections": [{"opens": f"{L}, opt-in.", "to": "region", "blocks": [N(x) for x in readme],
                                     "next": ["lead", "The 2B, rebuilt."]}],
                       "outside": [N(x) for x in readme_out]},
            "site": {"sections": [{"opens": site[0], "to": "region", "blocks": [N(x) for x in site],
                                   "next": ["h2", "Use it with Grux AI today"]}],
                     "outside": [N(x) for x in site_out]},
            "scoreboard": {"sections": [{**s, "blocks": [N(x) for x in s["blocks"]]} for s in board],
                           "outside": [N(x) for x in board_out]},
            "product": {"sections": [], "outside": [N(x) for x in product_out]},
        }
    return {"note": "Written by build_v1.py --text from the v1.json whose sha256 is v1_sha256; read by check.py, which "
                    "rebuilds this text from v1.json on every run and fails when this file or a surface differs from it. "
                    "Never edit by hand: change the words in check.py's frozen_text and run build_v1.py --text again.",
            "v1_sha256": sha, "tags": out}


def blob_burst(registry, v1, n):
    """n ranged GETs at once, spread over every layer of every tag, each at a different offset."""
    layers, missing = [], []
    for tag, d in v1["tags"].items():
        try:   # a tag the registry does not serve yet is a FAIL line, not a traceback that hides the rest
            body, _ = fetch(f"{registry.rstrip('/')}/v2/grux/grux-local/manifests/{tag}",
                            {"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        except Exception as e:
            missing.append(f"{tag} ({e})")
            continue
        layers += [(l["digest"], l["size"]) for l in json.loads(body)["layers"] if l["size"] > 4096]
    layers = sorted(set(layers), key=lambda x: -x[1])
    if not layers:   # every manifest failed: still a FAIL line and the summary, never a ZeroDivisionError
        print(f"FAIL blobs: no layers to fetch, no manifest for {', '.join(missing)}")
        return False
    jobs = []
    for i in range(n):
        digest, size = layers[i % len(layers)]
        start = (i * 7919 * 4096) % max(1, size - 4096)
        jobs.append((digest, start))

    def one(job):
        digest, start = job
        url = f"{registry.rstrip('/')}/v2/grux/grux-local/blobs/{digest}"
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start + 4095}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status if len(r.read()) == 4096 else -1
        except urllib.error.HTTPError as e:
            return e.code
        except Exception:
            return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(n, 40)) as pool:
        codes = list(pool.map(one, jobs))
    bad = [c for c in codes if c != 206]
    ok = len(bad) <= n * 0.05 and not missing
    print(f"{'PASS' if ok else 'FAIL'} blobs: {n - len(bad)} of {n} ranged GETs answered 206 across "
          f"{len(layers)} layers" + (f", failures {sorted(bad)}" if bad else "")
          + (f", no manifest for {', '.join(missing)}" if missing else ""))
    return ok


def _raw(method, url, headers=None):
    """One request, no redirect followed, no body read: (status, lowercased headers). A blob body is never pulled."""
    u = urllib.parse.urlsplit(url)
    conn = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.netloc, timeout=30)
    try:
        conn.request(method, u.path + (f"?{u.query}" if u.query else ""), headers={**UA, **(headers or {})})
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}
    finally:
        conn.close()


def pull_path(registry, v1):
    """Ollama 0.40.8's pull, step by step, for every tag whose layers are not tensor blobs (a GGUF, like the 2b since
    2026-11-24). Such a pull goes through server/images.go downloadBlob, which (1) HEADs a layer with a same-host-only
    redirect policy (remoteBlobLayer, makeRequest): a cross-host redirect there is "blocked redirect to a different
    host", the error that failed every :2b pull for about 20 minutes on 2026-11-24; and (2) GETs it once to find a
    direct URL, then calls resp.Location(): an answer with no Location ("http: no Location header in response", what
    a preview host gives) fails too, and the Location must answer a ranged GET with 206. MLX tags (tensor layers) take
    the transfer path, which blob_burst covers. Not modelled: Ollama's private-address refusal for a redirect target
    (redirect.go ValidateRedirectTarget; our target is pages.dev) and its user agent (this sends UA, so a rule keyed
    on Ollama's agent would not show here). Returns the number of tags that failed."""
    base, failed = registry.rstrip("/"), 0
    host = urllib.parse.urlsplit(base).hostname
    for tag in v1["tags"]:
        url = f"{base}/v2/grux/grux-local/manifests/{tag}"
        try:
            body, _ = fetch(url, {"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
            m = json.loads(body)
            blobs = [m["config"]] + list(m["layers"])   # Ollama appends the config to the layers it pulls
            gguf = not any(l["mediaType"].endswith(".tensor") for l in m["layers"])
        except Exception as e:
            print(f"FAIL pullpath {tag}: no usable manifest ({e!r})")
            failed += 1
            continue
        if not gguf:
            continue
        problems, targets = [], set()
        for l in blobs:
            try:
                blob = f"{base}/v2/grux/grux-local/blobs/{l['digest']}"
                st, h = _raw("HEAD", blob)
                if st in (301, 302, 303, 307, 308) and urllib.parse.urlsplit(h.get("location", "")).hostname not in (None, host):
                    problems.append(f"{l['digest'][7:19]} HEAD {st} to {urllib.parse.urlsplit(h['location']).hostname} (Ollama blocks a cross-host redirect here)")
                elif st != 200 or h.get("content-length") != str(l["size"]):
                    problems.append(f"{l['digest'][7:19]} HEAD {st}, length {h.get('content-length')} (want {l['size']})")
                st, h = _raw("GET", blob)
                loc = h.get("location")
                if st not in (200, 301, 302, 303, 307, 308):   # download.go run(): any other status is an error
                    problems.append(f"{l['digest'][7:19]} GET {st} (Ollama accepts only 200 or a redirect here)")
                    continue
                if not loc:
                    problems.append(f"{l['digest'][7:19]} GET {st} with no Location (Ollama needs one to find the blob)")
                    continue
                loc = urllib.parse.urljoin(blob, loc)   # Go's resp.Location() resolves a relative one the same way
                if base.startswith("https://") and not loc.startswith("https://"):
                    problems.append(f"{l['digest'][7:19]} Location {loc[:60]} drops https (Ollama refuses the downgrade)")
                    continue
                st2, h2 = _raw("GET", loc, {"Range": "bytes=0-0"})
                if st2 != 206:
                    problems.append(f"{l['digest'][7:19]} Location answered {st2} to a ranged GET, not 206")
                targets.add(urllib.parse.urlsplit(loc).hostname)
            except Exception as e:
                problems.append(f"{str(l.get('digest', '(no digest)') if isinstance(l, dict) else l)[7:19] or l!r} error {e!r}")
        ok = not problems
        failed += not ok
        if ok:
            print(f"PASS pullpath {tag}: {len(m['layers']) + 1} blobs, each HEAD answered on {host}, each GET redirected "
                  f"to {', '.join(sorted(targets))} and answered 206 there")
        else:
            print(f"FAIL pullpath {tag}: {len(problems)} problems across {len(m['layers']) + 1} blobs on {host}")
        for p in problems[:8]:
            print(f"     {p}")
    return failed


def main():
    ap = argparse.ArgumentParser()
    for k, v in LIVE.items():
        ap.add_argument("--" + k, default=v)
    ap.add_argument("--results", default=os.path.join(HERE, "v1.json"))
    ap.add_argument("--blobs", type=int, default=0, help="ranged blob GETs to fire at once (0 = skip)")
    ap.add_argument("--frozen", help="the frozen text file, which must equal frozen_text(v1.json) (default: "
                                     "frozen-text.json beside --results)")
    a = ap.parse_args()
    v1_raw = open(a.results, "rb").read()
    v1 = json.loads(v1_raw)
    rows, headline, allowed, of, hc = expected(v1)
    old = blog_view(v1)
    _, headline_old, allowed_old, _, _ = expected(old)
    headline["blog"] = headline_old["blog"]
    scoped, problems = baselines(v1)
    scoped_old, problems_old = baselines(old)
    problems += [p for p in problems_old if p not in problems]
    failed = len(problems)
    for p in problems:
        print(f"FAIL v1.json: {p}")
    # A box tag's section on each surface, and every block outside it that names it, are frozen (frozen_check). Nothing
    # here runs for a v1.json with no box tag, so such a run prints what it did before.
    boxed = [t for t, d in v1["tags"].items() if "box_sets" in d]
    frozen = None
    if boxed:
        path = a.frozen or os.path.join(os.path.dirname(os.path.abspath(a.results)), "frozen-text.json")
        frozen, why = load_frozen(path, v1, v1_raw)
        if why:
            print(f"FAIL frozen text: {why}")
            failed += 1
        else:
            print(f"PASS frozen text: {path} is frozen_text(v1.json), rebuilt here from v1.json")

    def freeze(name, raw, src, rest=None):
        n_sec, n_blocks, n_named, bad = frozen_check(raw, [(t, frozen["tags"][t][name], {
            (k, of) for k, of in own_counts(v1, t) if name != "scoreboard" or of not in weekly(v1["tags"][t])})
            for t in boxed], rest)
        want = sum(len(frozen["tags"][t][name]["sections"]) for t in boxed)
        allow = sum(len(frozen["tags"][t][name]["outside"]) for t in boxed)
        # A surface with no section of its own (the product page) passes only with every allowlisted block found.
        ok = not bad and n_sec == want and (want > 0 or n_named == allow > 0)
        print(f"{'PASS' if ok else 'FAIL'} {name} frozen {', '.join(v1['tags'][t]['label'] for t in boxed)}: "
              f"{n_sec} of {want} sections found, {n_blocks} blocks compared, {n_named} other blocks name it or "
              f"follow one ({allow} allowlisted), {len(bad)} problems ({src})")
        for b in bad:
            print(f"     {b}")
        return ok
    for name in ("card", "readme", "site", "blog"):
        src = getattr(a, name)
        try:
            raw, _ = fetch(src)
        except Exception as e:
            print(f"FAIL {name}: could not read {src}: {e}")
            failed += 1
            continue
        md = raw.decode("utf-8", "replace")
        if name == "readme" and not re.search(r"^> \*\*[^\n]*?Grux Local", md, re.M):
            print(f"FAIL readme: no Grux Local callout (a blockquote opening in bold that names Grux Local) in {src}")
            failed += 1
            continue
        ours = readme_scope(md).encode() if name == "readme" else raw
        text = text_of(ours, src)
        want = ([] if name == "blog" else rows) + headline.get(name, [])
        view = old if name == "blog" else v1
        # A box tag's section: a surface that must carry it and has none fails; its numbers count only there (ctx).
        spans = box_spans(ours, text, view)
        miss = [label for _, label, rx in want if not re.search(rx, text)]
        nosec = [] if name == "blog" else [view["tags"][t]["label"] for t, sp in spans.items() if sp is None]
        ctx = box_context(text, spans, view)
        n, bad = shape(text, allowed_old if name == "blog" else allowed, of, hc, ctx)
        claims = absolutes(text, view)
        n_scope, loose = unscoped(text, sentences_of(ours), table_spans(ours, text),
                                  scoped_old if name == "blog" else scoped, view, ctx)
        # Prose (the blog) has no table shapes, so there every row matching is the floor instead.
        ok = not miss and not nosec and not bad and not claims and not loose and \
            (n > 0 or (name == "blog" and bool(want)))
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {len(want) - len(miss)} of {len(want)} rows match, "
              f"{n} numbers checked by shape, {len(bad)} wrong, {len(claims)} absolute claims, "
              f"{n_scope} other-Mac numbers checked, {len(loose)} unscoped ({src})")
        for label in miss:
            print(f"     missing or different: {label}")
        for label in nosec:
            print(f"     no {label} section: no heading or bold lead opens with its label")
        for b in bad:
            print(f"     not a v1.json number: {b!r}")
        for c in claims:
            print(f"     absolute claim: {c}")
        for c in loose:
            print(f"     unscoped: {c}")
        if frozen and name != "blog":   # the blog is dated and carries no box tag
            # The Grux README's blocks outside its callout and Grux Local section are read for a name of the build too.
            failed += not freeze(name, ours, src, readme_rest(md).encode() if name == "readme" else None)
    for name in ("scoreboard", "product") if frozen else ():   # read for the frozen text alone
        src = getattr(a, name)
        try:
            raw = fetch(src)[0]
        except Exception as e:
            print(f"FAIL {name}: could not read {src}: {e}")
            failed += 1
            continue
        failed += not freeze(name, raw, src)
    for tag, d in v1["tags"].items():
        for ref in [tag] + d["aliases"]:
            url = f"{a.registry.rstrip('/')}/v2/grux/grux-local/manifests/{ref}"
            try:
                body, hdr = fetch(url, {"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
                got = "sha256:" + hashlib.sha256(body).hexdigest()
                served = {k.lower(): v for k, v in hdr.items()}.get("docker-content-digest")
                ok = got == d["manifest_digest"] == served
            except Exception as e:
                got, served, ok = f"error {e}", None, False
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'} registry {ref}: body {got if got.startswith('error') else got[:19]}, header {str(served)[:19]}, "
                  f"v1.json {d['manifest_digest'][:19]} ({url})")
    failed += pull_path(a.registry, v1)
    if a.blobs:
        failed += not blob_burst(a.registry, v1, a.blobs)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
