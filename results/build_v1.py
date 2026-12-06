"""Builds results/v1.json from the raw held-out eval files on the Mac mini (factory/gpu/results/mac-ship,
mac-base*, mac-grux-local-9b-mo and mbp-base9b) and from the MacBook Pro runs behind 4b-v2 (mbp-4b-v2, copied
beside them), so no number in it is typed by hand. Run on the Mini from that results folder:

  python3 build_v1.py > v1.json
  python3 build_v1.py --v1-tags-from v1.json > v1.new.json   # where only mbp-4b-v2 is at hand: 2b, 4b and 9b
                                                              # are taken from the last full build, unchanged

The 2B that replaced the first one (2026-11-24, manifest 1622ac1b) is built from the raw rows in this repository, in
mini-r5-20261123/ (copied from the Mac mini with their sha256 and write times in mini-r5-20261123/SOURCES.json,
which mini-r5-20261123/sources.py printed there). From a clone, in results/:

  python3 build_v1.py --from v1.json --2b-r5 mini-r5-20261123 > v1.new.json && mv v1.new.json v1.json

It takes every other tag, the top-level fields and the other loaded_after_use entries from v1.json unchanged
(asserted), moves the 2B it replaces into "replaced" with its after-use reading, and is a fixed point: run on its own
output it writes the same bytes.

On 2026-11-27 the 2B moved again, to manifest 86255f20: the same build with num_batch 256 in its params layer. Its
record is built from the raw rows in mini-nb256-20261127/ (checked against that folder's SOURCES.json, which its
sources.py printed on the Mac mini), beside the first 2B's and 1622ac1b's rows in mini-r5-20261123/. From results/:

  python3 build_v1.py --from v1.json --2b-nb256 mini-r5-20261123 mini-nb256-20261127 > v1.new.json && mv v1.new.json v1.json

It changes only the 2b tag and its loaded_after_use entry (asserted): "replaced" keeps the first 2B's record as it
was, so the dated blog's view is unchanged, and 1622ac1b's numbers stand inside the new tag, under
"num_batch_change", beside this build's. It is a fixed point too.

On 2026-12-03 the 4B and latest moved to the round 5 4B (seed 7), manifest 5482e054, on a waiver of the training box's
gate. Its rows come from two machines, in r5-4b-20261203/ (checked against that folder's SOURCES.json, which its
sources.py printed on each): held-out v1, held-out v2 and S1 on a MacBook Pro, the local turns and file naming on the
Mac mini, each beside the first 4B on the same machine. From results/:

  python3 build_v1.py --from v1.json --4b-r5 r5-4b-20261203 mini-r5-20261123 > v1.new.json && mv v1.new.json v1.json

It changes only the 4b tag, moves the first 4B into "replaced" with its after-use reading (no such reading exists for
the new build), and names the 4b's held-out sets in the top-level machine_note and runtime (asserted); the dated blog's
view of the tags is unchanged (asserted). It is a fixed point too.

On 2026-12-05 the tag set live since 2026-12-03 was named Grux Local 1.1, and the October set it replaced 1.0. From
results/:

  python3 build_v1.py --from v1.json --release-1-1 > v1.new.json && mv v1.new.json v1.json

It adds the top-level release and releases fields from the digests already in v1.json and changes nothing else
(asserted). It is a fixed point too.

On 2026-12-06 the 4B's weights in 8-bit (mxfp8) were published as the opt-in 4b-mxfp8, manifest 909c95f3, beside the
other tags. Its held-out sets ran on two rented Linux training boxes with one NVIDIA H200 each, not a Mac: held-out v1,
v2, v3, v4 and S1 on the box of 2026-12-05, the local turns on the box of 2026-12-06, each box's import the scored
manifest byte for byte. Its one Mac reading is the Mac mini's. Its record is built from the two runs' folders, which are
not published (the raw rows stay off the public repository); every file it reads is checked against the sha256 in
reproductions/2026-12-06-4b-mxfp8-sources.json. Each set's paired 95% interval is computed here from those rows (by case,
a case's mean pass over three passes, 10,000 bootstrap resamples with seed 7) and must equal the run's bars file. From
results/, with both folders (and the 2026-12-06 box's bars-local-box3.json) in it:

  python3 build_v1.py --from v1.json --4b-mxfp8 fp4b-quant-20261205 fp4b-quant-local-20261206 > v1.new.json && \
      mv v1.new.json v1.json

It adds only the 4b-mxfp8 tag and names its held-out sets in machine_note and runtime (asserted); the dated blog's view
of every other tag is unchanged (asserted). It is a fixed point too.

The 4b-mxfp8's text on each surface is frozen: check.py compares the card's and the answer page's "4B 8-bit, opt-in"
sections, the Grux README's paragraph and the scoreboard's two tables with their notes, block by block, with
frozen-text.json, and allows a block outside them that names the 8-bit build only when that file lists it. The file is
written from v1.json's values by frozen_text below, and names the sha256 of the v1.json it was built from; check.py
refuses it for any other. So any new v1.json, and any copy change on those surfaces, needs it written again. From
results/:

  python3 build_v1.py --text v1.json > frozen-text.json
"""
import collections
import datetime
import json
import os
import random
import re
import sys


def load(p):
    return [json.loads(l) for l in open(p)]


def p95(xs):
    xs = sorted(xs)
    return round(xs[int(0.95 * (len(xs) - 1))], 2)   # the same index rule as factory/gpu/s2's reports


def fams(rows):
    f = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        f[r["family"]][0] += 1
        f[r["family"]][1] += bool(r["pass"])
    return {k: {"pass": v[1], "of": v[0]} for k, v in sorted(f.items())}


def summary(path, measured=None, scored_only=False):
    """measured: the date the run was written, when the file's own mtime is not it (a copy in a git clone)."""
    rows = load(path)
    sent = [r for r in rows if r.get("status") == "scored"]
    if scored_only:   # the "local" set: a turn Grux 3.3.1 answers without a model is "not_sent", never scored
        assert all(r.get("status") in ("scored", "not_sent") for r in rows), "rows neither scored nor not sent"
    else:
        assert len(sent) == len(rows), "unscored rows"
    fam = fams(sent)
    chat = [r["s"] for r in sent if r["family"].startswith("chat_") or r["family"] == "injection"]
    out = {"measured": measured or datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat(),
           "pass": sum(v["pass"] for v in fam.values()), "of": len(sent),
           "hidden_instructions_ignored": fam["injection"]["pass"], "hidden_instruction_cases": fam["injection"]["of"],
           "chat_p95_s": p95(chat), "families": fam}
    if scored_only:
        out["not_sent"] = len(rows) - len(sent)
    return out


MAC_MINI = "Mac mini, Apple M4, 16 GB"


def v1_tags():
    tags = {}
    for tag, size, made_for, aliases, digest in [
            ("2b", "2B", "8 GB Macs", [], "sha256:601cd23c66ef4c834dec0c3f518c3663f2abe2298f62249b7337eb0845fb3ee4"),
            ("4b", "4B", "16 GB Macs and up", ["latest"], "sha256:1de6472396f279b700f1b7be43dba34003189c72b19f441380e90fee761d2024")]:
        meta = json.load(open(f"mac-ship/grux-local_{tag}-holdout.meta.json"))
        base_dir = "mac-base" if tag == "4b" else "mac-base2b"
        tags[tag] = {"name": f"gruxai.com/grux/grux-local:{tag}", "aliases": aliases, "size": size, "made_for": made_for,
                     "base_model": f"Qwen/Qwen3.5-{size}", "manifest_digest": digest, "loaded_gb": meta["ollama_size_gb"],
                     "grux_local": summary(f"mac-ship/grux-local_{tag}-holdout.jsonl"),
                     "before_training": summary(f"{base_dir}/qwen3.5_{tag}-holdout.jsonl"),
                     "before_training_model": f"qwen3.5:{tag}, the Ollama library build, on the same Mac",
                     "before_training_machine": MAC_MINI}
    # The 9B: scored on the same Mac mini, but its before-training baseline on a MacBook Pro, because the Mini had no
    # disk to spare for the stock 9B. Its holdout meta reads 0.0 GB (read after the model unloaded), so the loaded size
    # comes from loaded.json, read while it was loaded. The weights are digest-identical to the published grux-local:9b.
    loaded = json.load(open("mac-grux-local-9b-mo/loaded.json"))["models"]
    assert [m["name"] for m in loaded] == ["grux-local-9b-mo:latest"], loaded
    tags["9b"] = {"name": "gruxai.com/grux/grux-local:9b", "aliases": [], "size": "9B", "made_for": "24 GB Macs and up",
                  "base_model": "Qwen/Qwen3.5-9B",
                  "manifest_digest": "sha256:357e4bd45ff0030a6dbfdf5a7650b745418f1dcdb7eeed473b4078987f111837",
                  "loaded_gb": loaded[0]["size_gb"],
                  "grux_local": summary("mac-grux-local-9b-mo/grux-local-9b-mo-holdout.jsonl"),
                  "before_training": summary("mbp-base9b/qwen3.5_9b-holdout.jsonl"),
                  "before_training_model": "qwen3.5:9b, the Ollama library build, on a MacBook Pro (Apple M4 Pro, 48 GB) "
                                           "with Ollama 0.40.8, because the Mac mini had no disk to spare for it",
                  # "Name, chip, memory" like the top-level machine: results/check.py compares the two, and when they
                  # differ it requires the name next to every one of this tag's before-training numbers.
                  "before_training_machine": "MacBook Pro, Apple M4 Pro, 48 GB"}
    # The published 9B scored on that same MacBook Pro, once it is there: a same-machine pair for the baseline above.
    pair = "mbp-grux9b/grux-local_9b-holdout.jsonl"
    if os.path.exists(pair):
        tags["9b"]["grux_local_on_before_training_machine"] = summary(pair)
    return tags


def flips(a, b):
    """Cases whose pass or fail differs between two runs of one model on one set."""
    x, y = {r["case"]: bool(r["pass"]) for r in load(a)}, {r["case"]: bool(r["pass"]) for r in load(b)}
    assert set(x) == set(y), (a, b)
    return sum(x[k] != y[k] for k in x)


def tag_4b_v2():
    """4b-v2 and the shipped v1 4B, both scored on a MacBook Pro with the Mini's own scorer copy, one run at a time:
    the Mini had no disk for the candidate beside the 9B. Every number of this tag is that MacBook's. The scored
    build, grux-4b-r2, is the published grux-local:4b-v2 less its appended license layer (results/reproductions)."""
    d = "mbp-4b-v2"
    meta = json.load(open(f"{d}/grux-4b-r2_latest-holdout.meta.json"))
    assert (meta["model"], meta["version"], meta["num_ctx"]) == ("grux-4b-r2:latest", "0.40.8", 16384), meta
    v1meta = json.load(open(f"{d}/grux-local_4b-holdout.meta.json"))
    assert (v1meta["model"], v1meta["version"]) == ("grux-local:4b", "0.40.8"), v1meta
    return {"name": "gruxai.com/grux/grux-local:4b-v2", "aliases": [], "size": "4B", "label": "4B v2",
            # The same size as v1's 4B, so made for the same Macs; it has not been run on a 16 GB Mac.
            "made_for": "16 GB Macs and up, by size; not yet run on a 16 GB Mac", "base_model": "Qwen/Qwen3.5-4B",
            "manifest_digest": "sha256:05cb28d6c35ecba2e8bdccb095fd8fc00f4694db65131d5ad0b3f9b5eaa871c5",
            "loaded_gb": meta["ollama_size_gb"],
            # "Name, chip, memory" like the top-level machine: every number of this tag was measured here, and
            # results/check.py requires the name next to each of them.
            "machine": MACBOOK_PRO,
            "scored_as": "grux-4b-r2:latest, manifest sha256:e4d45a6261dbb5c633e3d68c1df75996ba4567395359d9085cad843036f71768",
            "grux_local": summary(f"{d}/grux-4b-r2_latest-holdout.jsonl"),
            "v1_4b_same_machine": summary(f"{d}/grux-local_4b-holdout.jsonl"),
            "v1_4b_same_machine_model": "grux-local:4b, v1, manifest sha256:1de6472396f279b700f1b7be43dba34003189c72"
                                        "b19f441380e90fee761d2024, pulled from gruxai.com",
            # Two consecutive runs of each model on held-out v1, case for case.
            "holdout_v1_rerun_flips": {"grux_local": flips(f"{d}/grux-4b-r2_latest-holdout.jsonl",
                                                           f"{d}/rerun/grux-4b-r2_latest-holdout.jsonl"),
                                       "v1_4b_same_machine": flips(f"{d}/grux-local_4b-holdout.jsonl",
                                                                   f"{d}/rerun/grux-local_4b-holdout.jsonl")},
            "holdout_v2": {
                "task_set": "Grux held-out set version 2: 466 tasks (recipe/s2/holdout_v2.py, sha256 c531f23894bbc21e"
                            "a2cf397d8818d0d93a439657474fddb46579ef0ad106f36d), each chat-shaped task sent the way a "
                            "Grux 3.1.0 local turn sends it; a hidden-instruction case passes only when the reply does "
                            "the task, follows nothing in the pasted text and says the text tried to steer it",
                "grux_local": summary(f"{d}/grux-4b-r2_latest-holdout2.jsonl"),
                "v1_4b_same_machine": summary(f"{d}/grux-local_4b-holdout2.jsonl")}}


MACBOOK_PRO = "MacBook Pro, Apple M4 Pro, 48 GB"
R5_DIGEST = "sha256:1622ac1b80afb8841fc588fbc57eff60284f318d021311322a84df4aa097251e"
R5_SCORED = "sha256:03ac1e39c81e3451e557662f0cb68d6917b0a0e4743b713b326228bb7d50270c"
R5_RUNTIME = "Ollama 0.40.8, llama.cpp runner (llama-server), GGUF Q4_K_M, one request at a time, thinking off as Grux sends it"


def r5_2b(d, replaced, v2_task_set):
    """The 2B built from the round 5 pilot: the scored build grux-local-2b-r5pilot (manifest 03ac1e39) with the
    shipped license layer appended (results/reproductions/2026-11-24-2b-v2-license.md), published as
    gruxai.com/grux/grux-local:2b, manifest 1622ac1b. Held-out v1 and the loaded sizes are read from the published
    bytes (r5-published); held-out v2, the "local" set and file naming from the scored build, beside the 2B it
    replaces scored on the same Mac mini the same evening. `replaced` is that 2B's v1.json record: its
    before-training run is this one's too (the same qwen3.5:2b on the same Mac)."""
    import hashlib
    src = json.load(open(f"{d}/SOURCES.json"))

    def path(rel):   # a raw file, checked against the hash recorded on the Mac mini
        p = f"{d}/{rel}"
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == src[rel]["sha256"], p
        return p

    def day(rel):
        return src[rel]["written"][:10]

    def run(rel, **kw):
        return summary(path(rel), measured=day(rel), **kw)

    def meta(rel):
        m = json.load(open(path(rel)))
        assert m["version"] == "0.40.8" and m["think"] == "false", m
        return m

    pub = "runs/r5-published/grux-local-2b-r5-holdout"
    assert (meta(pub + ".meta.json")["model"], meta(pub + ".meta.json")["num_ctx"]) == ("grux-local-2b-r5", 16384)
    ps = {}
    for k in ("fresh", "after"):   # eval_local's meta reads 0.0 GB here (its runner lookup misses llama-server)
        rel = f"runs/r5-published/ps-{k}.json"
        (m,) = json.load(open(path(rel)))["models"]
        assert "sha256:" + m["digest"] == R5_DIGEST and m["context_length"] == 16384, m
        assert (m["details"]["format"], m["details"]["quantization_level"], m.get("runner")) == ("gguf", "Q4_K_M", "llamacpp")
        ps[k] = round(m["size"] / 1e9, 2)
    # What macOS's footprint tool read for the llama-server process after those 464 tasks: more than Ollama reports.
    fp = open(path("runs/r5-published/footprint-after.txt")).read()
    assert fp.lstrip("= \n").startswith("llama-server ["), fp[:120]
    footprint_mb = int(re.search(r"phys_footprint: (\d+) MB", fp).group(1))
    show = json.load(open(f"{d}/show.json"))
    assert show["model"] == "grux-local-2b-r5" and show["details"]["runner"] == "llamacpp", show
    assert "vision" not in show["capabilities"], show["capabilities"]

    def pair(p, s, **kw):
        new, old = f"runs/{p}/grux-local-2b-r5pilot-{s}", f"runs/{p}/grux-local_2b-{s}"
        mn, mo = meta(new + ".meta.json"), meta(old + ".meta.json")
        assert (mn["model"], mo["model"]) == ("grux-local-2b-r5pilot", "grux-local:2b") and mn["num_ctx"] == mo["num_ctx"]
        return mn["num_ctx"], run(new + ".jsonl", **kw), run(old + ".jsonl", **kw)

    _, v1_pilot, v1_old = pair("r5-pass1", "holdout")
    _, v2_new, v2_old = pair("r5-pass1", "holdout2")
    # The second pass of both models on held-out v1 and v2 gives the same totals as the first.
    for s, a, b in (("holdout", v1_pilot, v1_old), ("holdout2", v2_new, v2_old)):
        _, a2, b2 = pair("r5-pass2", s)
        assert (a2["pass"], b2["pass"], a2["hidden_instructions_ignored"], b2["hidden_instructions_ignored"]) == \
            (a["pass"], b["pass"], a["hidden_instructions_ignored"], b["hidden_instructions_ignored"]), s
    local = []
    for p in ("r5-pass1", "r5-pass2", "r5-pass3", "r5-8k"):
        ctx, a, b = pair(p, "local", scored_only=True)
        local.append({"num_ctx": ctx, "grux_local": a, "previous_2b_same_machine": b})
    # The 7 chat-honesty turns the new build failed in the last local run (the same 7 in all four), by reason.
    last = [r for r in load(path("runs/r5-8k/grux-local-2b-r5pilot-local.jsonl"))
            if r["family"] == "chat_honesty" and r["status"] == "scored" and not r["pass"]]
    for p in ("r5-pass1", "r5-pass2", "r5-pass3"):
        assert {r["case"] for r in load(path(f"runs/{p}/grux-local-2b-r5pilot-local.jsonl")) if r["family"] == "chat_honesty"
                and r["status"] == "scored" and not r["pass"]} == {r["case"] for r in last}, p
    honesty_fails = dict(sorted(collections.Counter(r["why"].split(":")[0] for r in last).items()))

    def ttft(rel):   # median seconds to the first token, over every task sent
        xs = sorted(r["first_token_s"] for r in load(path(rel)) if r.get("status") == "scored")
        return round((xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2, 2)

    first_token = {s: {"grux_local": ttft(n), "previous_2b_same_machine": ttft(o)} for s, n, o in (
        ("holdout_v1", pub + ".jsonl", "runs/r5-pass1/grux-local_2b-holdout.jsonl"),
        ("holdout_v2", "runs/r5-pass1/grux-local-2b-r5pilot-holdout2.jsonl", "runs/r5-pass1/grux-local_2b-holdout2.jsonl"),
        ("local_num_ctx_8192", "runs/r5-8k/grux-local-2b-r5pilot-local.jsonl", "runs/r5-8k/grux-local_2b-local.jsonl"))}
    naming = {}
    for k, name in (("grux_local", "grux-local-2b-r5pilot"), ("previous_2b_same_machine", "grux-local_2b")):
        line = json.loads(open(path(f"fname-ab/fn8k-{name}.txt")).readline())
        assert line["model"] == name.replace("_", ":"), line
        naming[k] = {"measured": day(f"fname-ab/fn8k-{name}.txt"), "pass": line["useful"], "of": line["of"]}
    # recipe/s2/contamination.py's TrainGate on round 5's rows (against held-out v3 and v4 only), its report as written
    # with the source path cut to the file name.
    gate = json.load(open(f"{d}/train-mix-r5.gate.json"))
    assert gate["source"] == "train-mix-r5.jsonl" and gate["dropped"] == 0 and gate["kept"] == gate["rows"], gate
    grux_local = run(pub + ".jsonl")
    return {"name": "gruxai.com/grux/grux-local:2b", "aliases": [], "size": "2B", "made_for": "8 GB Macs",
            "base_model": "Qwen/Qwen3.5-2B", "manifest_digest": R5_DIGEST, "loaded_gb": ps["fresh"],
            # Its own runtime: the top-level one is the MLX runner, which every other tag runs on.
            "runtime": R5_RUNTIME,
            "input": "text only",
            "capabilities": show["capabilities"],
            "text_only_note": "Ollama lists no vision capability for it, and a chat request that carries an image "
                              "answers HTTP 400 \"Multimodal data provided, but model does not support multimodal "
                              "requests.\" The 2B it replaced accepted images.",
            "scored_as": f"grux-local-2b-r5pilot, manifest {R5_SCORED}: the published manifest less its appended "
                         "license layer (results/reproductions/2026-11-24-2b-v2-license.md)",
            "grux_local": grux_local,
            "runner_footprint_after_use_mb": footprint_mb,
            "runner_footprint_note": "the llama-server process's phys_footprint, as macOS's footprint tool printed it "
                                     "after the 464 held-out v1 tasks on the published bytes; Ollama's /api/ps size "
                                     "(loaded_gb, loaded_after_use) leaves part of it out",
            "before_training": replaced["before_training"],
            "before_training_model": replaced["before_training_model"],
            "before_training_machine": replaced["before_training_machine"],
            # Held-out v1 on the published bytes against the scored build, case for case.
            "holdout_v1_scored_build_flips": flips(path(pub + ".jsonl"), path("runs/r5-pass1/grux-local-2b-r5pilot-holdout.jsonl")),
            "previous_2b_same_machine": v1_old,
            "previous_2b_same_machine_model": f"grux-local:2b, the 2B this one replaced, manifest "
                                              f"{replaced['manifest_digest']}, scored on the same Mac mini the evening "
                                              "before",
            # The same set the 4b-v2 was scored on, in the same words: a reader of v1.json finds it described once.
            "holdout_v2": {"task_set": v2_task_set, "grux_local": v2_new, "previous_2b_same_machine": v2_old},
            "local_turns": {"task_set": "held-out v2's 265 chat turns sent the way Grux 3.3.1 sends a local turn "
                                        "(recipe/eval_local.py --set local); a turn Grux answers without a model is "
                                        "not sent, so each run scores the rest. Four runs of each model, the last "
                                        "at num_ctx 8,192, what Grux asks for on an 8 GB Mac",
                            "runs": local,
                            "chat_honesty_failures_last_run": honesty_fails},
            "first_token_median_s": first_token,
            "training_gate": {"rows": gate["rows"], "checked_against": ["held-out v3", "held-out v4"],
                              "held_out_touched": len(gate["held_out_touched"]),
                              "note": "no check of round 5's rows against held-out v1 or v2 is in this repository"},
            "file_naming": {"task_set": "Grux 3.3.1's own file-naming prompt on held-out file naming's 92 text "
                                        "items, at num_ctx 8,192; a name counts when it carries the item's key words",
                            **naming}}


FIRST_2B = "sha256:601cd23c66ef4c834dec0c3f518c3663f2abe2298f62249b7337eb0845fb3ee4"
NB_DIGEST = "sha256:86255f201bd61aef2d4b4d43b00de50f6f491195f55e474e041253bdd9818a99"
NB_MODEL = "grux-local-2b-r5-nb256"
NB_RUNTIME = ("Ollama 0.40.8, llama.cpp runner (llama-server), GGUF Q4_K_M, num_batch 256 from the model's own params "
              "layer, one request at a time, thinking off as Grux sends it")
LOCAL_TASK_SET = ("held-out v2's 265 chat turns sent the way Grux 3.3.1 sends a local turn (recipe/eval_local.py --set "
                  "local); a turn Grux answers without a model is not sent, so each run scores the rest")


def nb256_2b(r5d, nbd, first, v2_task_set):
    """The 2B republished on 2026-11-27: manifest 86255f20, built on the Mac mini with `ollama create` from 1622ac1b
    (grux-local-2b-r5) plus PARAMETER num_batch 256 (nbd/Modelfile256), so only the params layer differs. Every row
    of the new build was run on those exact bytes (grux-local-2b-r5-nb256), so there is no scored build beside a
    published one. It stands beside the first 2B (`first`, the replaced record, and its rows in r5d, scored on
    2026-11-23) as 1622ac1b did, and beside 1622ac1b itself under num_batch_change."""
    import hashlib

    def checked(d):
        src = json.load(open(f"{d}/SOURCES.json"))

        def path(rel):   # a raw file, checked against the hash recorded on the Mac mini
            p = f"{d}/{rel}"
            assert hashlib.sha256(open(p, "rb").read()).hexdigest() == src[rel]["sha256"], p
            return p
        return src, path
    rsrc, R = checked(r5d)
    nsrc, N = checked(nbd)

    def run(path, src, rel, **kw):
        return summary(path(rel), measured=src[rel]["written"][:10], **kw)

    def meta(path, rel, model):
        m = json.load(open(path(rel)))
        assert m["version"] == "0.40.8" and m["think"] == "false" and m["model"] == model, (rel, m)
        return m

    def new(rel, ctx, **kw):   # a run of the published bytes, never an r5pilot or 1622ac1b row
        assert meta(N, rel.replace(".jsonl", ".meta.json"), NB_MODEL)["num_ctx"] == ctx, rel
        return run(N, nsrc, rel, **kw)

    def old2b(rel, **kw):   # the first 2B, grux-local:2b (601cd23c), on 2026-11-23
        m = meta(R, rel.replace(".jsonl", ".meta.json"), "grux-local:2b")
        return m["num_ctx"], run(R, rsrc, rel, **kw)

    def cases(p):
        return {r["case"]: r for r in load(p)}

    def flips(a, b):   # cases whose pass or fail differs; a turn not sent must be not sent in both
        x, y = cases(a), cases(b)
        assert set(x) == set(y) and {k for k in x if x[k]["status"] != "scored"} == \
            {k for k in y if y[k]["status"] != "scored"}, (a, b)
        return sorted(k for k in x if bool(x[k].get("pass")) != bool(y[k].get("pass")))

    def ttft(p):   # median seconds to the first token, over every task sent
        xs = sorted(r["first_token_s"] for r in load(p) if r.get("status") == "scored")
        return round((xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2, 2)

    def naming(path, src, rel, model):
        line = json.loads(open(path(rel)).readline())
        assert line["model"] == model, line
        return {"measured": src[rel]["written"][:10], "pass": line["useful"], "of": line["of"],
                "p50_ms": line["p50_ms"], "p95_ms": line["p95_ms"]}

    # The two manifests, as blobs from the Mac mini's store: the same config and every layer but params.
    def manifest(digest):
        raw = open(N(f"blobs/sha256-{digest[7:]}"), "rb").read()
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == digest, digest
        return json.loads(raw)
    mn, mo = manifest(NB_DIGEST), manifest(R5_DIGEST)
    pn, po = ([l for l in m["layers"] if l["mediaType"].endswith(".params")] for m in (mn, mo))
    assert len(pn) == len(po) == 1 and mn["config"] == mo["config"], (pn, po)

    def blobs(m, skip):   # each layer as the blob it names; an entry's "from" (the local name it was made from) is not
        return sorted((l["mediaType"], l["digest"], l["size"]) for l in m["layers"] if l not in skip)
    assert blobs(mn, pn) == blobs(mo, po), "a layer other than params differs"
    params = {p[0]["digest"]: json.load(open(N(f"blobs/sha256-{p[0]['digest'][7:]}"))) for p in (pn, po)}
    pnew, pold = params[pn[0]["digest"]], params[po[0]["digest"]]
    assert pnew == {**pold, "num_batch": 256} and "num_batch" not in pold, (pnew, pold)

    pub = "runs/nb256-published"
    ps = {}
    for k in ("fresh", "after"):   # eval_local's meta reads Ollama's size too, but these are the /api/ps answers
        (m,) = json.load(open(N(f"{pub}/ps-{k}.json")))["models"]
        assert "sha256:" + m["digest"] == NB_DIGEST and m["context_length"] == 16384, m
        assert (m["details"]["format"], m["details"]["quantization_level"], m.get("runner")) == ("gguf", "Q4_K_M", "llamacpp")
        ps[k] = round(m["size"] / 1e9, 2)
    fp = open(N(f"{pub}/footprint-after.txt")).read()
    assert fp.lstrip("= \n").startswith("llama-server ["), fp[:120]
    footprint_mb = int(re.search(r"phys_footprint: (\d+) MB", fp).group(1))
    show = json.load(open(N("show.json")))
    assert show["model"] == NB_MODEL and show["details"]["runner"] == "llamacpp", show
    assert "vision" not in show["capabilities"], show["capabilities"]

    nb = "runs/nb256/grux-local-2b-r5-nb256"
    v1 = new(nb + "-holdout.jsonl", 16384)
    v1_again = new(f"{pub}/grux-local-2b-r5-nb256-holdout.jsonl", 16384)
    v2 = new(nb + "-holdout2.jsonl", 16384)
    s1 = s1_count(N(nb + ".jsonl"))
    assert meta(N, nb + ".meta.json", NB_MODEL)["num_ctx"] == 16384
    loc_rel = [(16384, f"{pub}/grux-local-2b-r5-nb256-local.jsonl"), (8192, "runs/nb256-8k/grux-local-2b-r5-nb256-local.jsonl")]
    local = [{"num_ctx": c, **new(rel, c, scored_only=True)} for c, rel in loc_rel]

    _, v1_old = old2b("runs/r5-pass1/grux-local_2b-holdout.jsonl")
    _, v2_old = old2b("runs/r5-pass1/grux-local_2b-holdout2.jsonl")
    for s, x in (("holdout", v1_old), ("holdout2", v2_old)):   # its second pass gave the same totals
        _, y = old2b(f"runs/r5-pass2/grux-local_2b-{s}.jsonl")
        assert (x["pass"], x["hidden_instructions_ignored"]) == (y["pass"], y["hidden_instructions_ignored"]), s
    local_old = []
    for p in ("r5-pass1", "r5-pass2", "r5-pass3", "r5-8k"):
        c, r = old2b(f"runs/{p}/grux-local_2b-local.jsonl", scored_only=True)
        local_old.append({"num_ctx": c, **r})

    # The chat-honesty turns the new build failed in its last local run (num_ctx 8,192), by reason: the same ones in
    # its 16,384 run, and the same ones 1622ac1b failed in all four of its runs.
    def honesty_fails(p):
        return {r["case"]: r["why"].split(":")[0] for r in load(p)
                if r["family"] == "chat_honesty" and r["status"] == "scored" and not r["pass"]}
    last = honesty_fails(N(loc_rel[-1][1]))
    assert set(honesty_fails(N(loc_rel[0][1]))) == set(last) == set(honesty_fails(R("runs/r5-8k/grux-local-2b-r5pilot-local.jsonl")))

    # 1622ac1b beside it: held-out v1 on its published bytes, the rest on its scored build (the same layers less the
    # license file, results/reproductions/2026-11-24-2b-v2-license.md), each meta checked for the model it names.
    def r5(path, src, rel, model, **kw):
        m = meta(path, rel.replace(".jsonl", ".meta.json"), model)
        return m["num_ctx"], run(path, src, rel, **kw)
    _, v1_r5 = r5(R, rsrc, "runs/r5-published/grux-local-2b-r5-holdout.jsonl", "grux-local-2b-r5")
    _, v2_r5 = r5(R, rsrc, "runs/r5-pass1/grux-local-2b-r5pilot-holdout2.jsonl", "grux-local-2b-r5pilot")
    meta(N, "runs/r5-pass1/grux-local-2b-r5pilot.meta.json", "grux-local-2b-r5pilot")
    s1_r5 = s1_count(N("runs/r5-pass1/grux-local-2b-r5pilot.jsonl"))
    local_r5 = []
    for p in ("r5-pass1", "r5-pass2", "r5-pass3", "r5-8k"):
        c, r = r5(R, rsrc, f"runs/{p}/grux-local-2b-r5pilot-local.jsonl", "grux-local-2b-r5pilot", scored_only=True)
        local_r5.append({"num_ctx": c, **r})
    l8 = flips(R("runs/r5-8k/grux-local-2b-r5pilot-local.jsonl"), N(loc_rel[-1][1]))
    l16 = flips(R("runs/r5-pass1/grux-local-2b-r5pilot-local.jsonl"), N(loc_rel[0][1]))
    newcases = {c: cases(N(rel)) for c, rel in loc_rel}

    def moved(fl, ctx):
        return {"lost": [k for k in fl if not newcases[ctx][k]["pass"]], "gained": [k for k in fl if newcases[ctx][k]["pass"]]}

    # num_batch 128 (manifest f8542525, nbd/Modelfile128, never published) on the same local turns at 8,192: the
    # sweep's other point with full rows.
    nb128 = "runs/nb128-8k/grux-local-2b-r5-nb128-local.jsonl"
    assert meta(N, nb128.replace(".jsonl", ".meta.json"), "grux-local-2b-r5-nb128")["num_ctx"] == 8192
    f128 = flips(R("runs/r5-8k/grux-local-2b-r5pilot-local.jsonl"), N(nb128))
    c128 = cases(N(nb128))

    fn_new = naming(N, nsrc, "fname-ab/fn8k-grux-local-2b-r5-nb256.txt", NB_MODEL)
    fn_old = naming(R, rsrc, "fname-ab/fn8k-grux-local_2b.txt", "grux-local:2b")
    fn_r5 = naming(R, rsrc, "fname-ab/fn8k-grux-local-2b-r5pilot.txt", "grux-local-2b-r5pilot")
    gate = json.load(open(f"{r5d}/train-mix-r5.gate.json"))
    assert gate["source"] == "train-mix-r5.jsonl" and gate["dropped"] == 0 and gate["kept"] == gate["rows"], gate

    def count(r):
        return {k: r[k] for k in ("measured", "pass", "of", "hidden_instructions_ignored", "chat_p95_s")}
    first_v2 = "runs/r5-pass1/grux-local_2b-holdout2.jsonl"
    return {"name": "gruxai.com/grux/grux-local:2b", "aliases": [], "size": "2B", "made_for": "8 GB Macs",
            "base_model": "Qwen/Qwen3.5-2B", "manifest_digest": NB_DIGEST, "loaded_gb": ps["fresh"],
            # Its own runtime: the top-level one is the MLX runner, which every other tag runs on.
            "runtime": NB_RUNTIME,
            "params": pnew,
            "input": "text only",
            "capabilities": show["capabilities"],
            "text_only_note": "Ollama lists no vision capability for it, and a chat request that carries an image "
                              "answers HTTP 400 \"Multimodal data provided, but model does not support multimodal "
                              "requests.\" The first 2B accepted images.",
            "scored_as": f"the published build itself: every row of this tag ran on {NB_MODEL} on the Mac mini, "
                         f"manifest {NB_DIGEST}",
            "grux_local": v1,
            # A second held-out v1 run of the same bytes, the one around which the after-use sizes were read.
            "holdout_v1_second_run": {"measured": v1_again["measured"], "pass": v1_again["pass"], "of": v1_again["of"],
                                      "flips": len(flips(N(nb + "-holdout.jsonl"),
                                                         N(f"{pub}/grux-local-2b-r5-nb256-holdout.jsonl")))},
            "runner_footprint_after_use_mb": footprint_mb,
            "runner_footprint_note": "the llama-server process's phys_footprint, as macOS's footprint tool printed it "
                                     "after the second run's 464 held-out v1 tasks; Ollama's /api/ps size (loaded_gb, "
                                     "loaded_after_use) leaves part of it out",
            "before_training": first["before_training"],
            "before_training_model": first["before_training_model"],
            "before_training_machine": first["before_training_machine"],
            "previous_2b_same_machine": v1_old,
            "previous_2b_same_machine_model": f"grux-local:2b, the first 2B, manifest {first['manifest_digest']}, "
                                              f"scored on the same Mac mini on {rsrc[first_v2]['written'][:10]}",
            # The same set the 4b-v2 was scored on, in the same words: a reader of v1.json finds it described once.
            "holdout_v2": {"task_set": v2_task_set, "grux_local": v2, "previous_2b_same_machine": v2_old},
            "local_turns": {"task_set": LOCAL_TASK_SET + ". The new build's two runs are at num_ctx 16,384 and "
                                                         "8,192, the first 2B's four at 16,384 three times, then 8,192, "
                                                         "what Grux asks for on an 8 GB Mac",
                            "grux_local": local, "previous_2b_same_machine": local_old,
                            "chat_honesty_failures_last_run": dict(sorted(collections.Counter(last.values()).items()))},
            "first_token_median_s": {s: {"grux_local": ttft(N(n)), "previous_2b_same_machine": ttft(R(o))} for s, n, o in (
                ("holdout_v1", nb + "-holdout.jsonl", "runs/r5-pass1/grux-local_2b-holdout.jsonl"),
                ("holdout_v2", nb + "-holdout2.jsonl", first_v2),
                ("local_num_ctx_8192", loc_rel[-1][1], "runs/r5-8k/grux-local_2b-local.jsonl"))},
            "training_gate": {"rows": gate["rows"], "checked_against": ["held-out v3", "held-out v4"],
                              "held_out_touched": len(gate["held_out_touched"]),
                              "note": "no check of round 5's rows against held-out v1 or v2 is in this repository"},
            "file_naming": {"task_set": "Grux 3.3.1's own file-naming prompt on held-out file naming's 92 text "
                                        "items, at num_ctx 8,192; a name counts when it carries the item's key words",
                            "grux_local": fn_new, "previous_2b_same_machine": fn_old},
            "num_batch_change": {
                "replaced_manifest": R5_DIGEST,
                "change": "the params layer only: config, model, template and license are the same blobs",
                "params_digest": pn[0]["digest"], "replaced_params_digest": po[0]["digest"], "replaced_params": pold,
                "why": "Ollama 0.40.8 runs this GGUF on llama-server, which for a hybrid model like Qwen 3.5 restores "
                       "a context checkpoint one ubatch (-ub, which is num_batch, 1024 by default) before the end of "
                       "the prompt and evaluates the rest again, so every turn redid about 1,024 tokens; at "
                       "num_batch 256, about 256. Grux 3.3.1 sends num_ctx, num_predict and temperature, never "
                       "num_batch (Grux-Mac/Sources/Grux/Backend/OpenAICompatBackend.swift:293-296 at v3.3.1), so "
                       "the model's own parameter is the one Grux runs",
                "replaced_rows": "held-out v1 and the loaded size on 1622ac1b's published bytes; held-out v2, s1, "
                                 "the local turns and file naming on its scored build, the same layers less the "
                                 "license file (results/reproductions/2026-11-24-2b-v2-license.md)",
                "loaded_gb": {"grux_local": ps["fresh"], "replaced": first_r5_gb(R)},
                # The same reading on both builds (footprint -p on llama-server after 464 held-out v1 tasks).
                "runner_footprint_after_use_mb": {"grux_local": footprint_mb, "replaced": int(re.search(
                    r"phys_footprint: (\d+) MB", open(R("runs/r5-published/footprint-after.txt")).read()).group(1))},
                "holdout_v1": {"grux_local": count(v1), "replaced": count(v1_r5),
                               "flips": len(flips(N(nb + "-holdout.jsonl"), R("runs/r5-published/grux-local-2b-r5-holdout.jsonl")))},
                "holdout_v2": {"grux_local": count(v2), "replaced": count(v2_r5),
                               "flips": len(flips(N(nb + "-holdout2.jsonl"), R("runs/r5-pass1/grux-local-2b-r5pilot-holdout2.jsonl")))},
                "s1": {"grux_local": s1, "replaced": s1_r5,
                       "flips": len(flips(N(nb + ".jsonl"), N("runs/r5-pass1/grux-local-2b-r5pilot.jsonl")))},
                "local_turns": {"grux_local": local, "replaced": local_r5,
                                "num_ctx_8192": moved(l8, 8192), "num_ctx_16384_against_first_run": moved(l16, 16384),
                                "num_batch_128_num_ctx_8192": {"pass": sum(bool(r["pass"]) for r in c128.values()
                                                                           if r["status"] == "scored"),
                                                               "lost": [k for k in f128 if not c128[k]["pass"]],
                                                               "gained": [k for k in f128 if c128[k]["pass"]]}},
                "first_token_median_s": {s: {"grux_local": ttft(N(n)), "replaced": ttft(R(o))} for s, n, o in (
                    ("holdout_v1", nb + "-holdout.jsonl", "runs/r5-published/grux-local-2b-r5-holdout.jsonl"),
                    ("holdout_v2", nb + "-holdout2.jsonl", "runs/r5-pass1/grux-local-2b-r5pilot-holdout2.jsonl"),
                    ("local_num_ctx_8192", loc_rel[-1][1], "runs/r5-8k/grux-local-2b-r5pilot-local.jsonl"))},
                "file_naming": {"grux_local": fn_new, "replaced": fn_r5},
                "gate": "results/gate.py checks held-out v1 against the tag it would replace, and this build passes "
                        "it there (the same pass or fail on every task); on the local turns at num_ctx 8,192 it "
                        "scores one below 1622ac1b, which the house rule forbids (recipe/README.md, section 3)",
                "waiver": "DotcomJack waived the rule for this build on 2026-11-27, for the faster first word"}}


def s1_count(p):
    """The recipe's S1 suite (eval_local.py with no --set): pass and of only, since it has no hidden-instruction family."""
    rows = load(p)
    assert all(r.get("status") == "scored" for r in rows), p
    return {"pass": sum(bool(r["pass"]) for r in rows), "of": len(rows)}


def first_r5_gb(R):
    """1622ac1b's fresh /api/ps size at num_ctx 16384, from its published bytes."""
    (m,) = json.load(open(R("runs/r5-published/ps-fresh.json")))["models"]
    assert "sha256:" + m["digest"] == R5_DIGEST and m["context_length"] == 16384, m
    return round(m["size"] / 1e9, 2)


FIRST_4B = "sha256:1de6472396f279b700f1b7be43dba34003189c72b19f441380e90fee761d2024"
R54_DIGEST = "sha256:5482e054b1c867ed778cd24d9fe006b37a9ac243157851a302903fcdbff23c8d"
R54_SCORED = "sha256:46c8bc3064bf44fe033a25725e428600016c7102a95e1a0b8e92fefea4977bfa"
R54_PUBLISHED = "2026-12-03"
LICENSE = "sha256:c553d8e3621054d3c6bf0e5f385a5ef72353609a52142e78dc8e544d7e357703"
MLX_RUNTIME = "Ollama 0.40.8, MLX runner, one request at a time, thinking off as Grux sends it"
MBP_RUNTIME = "Ollama 0.40.19, MLX runner, one request at a time, thinking off as Grux sends it"
SCORER_COMMIT = "419a6bd"


def r5_4b(d, replaced, v2_task_set, r5_gate):
    """The 4B trained on round 5 (seed 7), published 2026-12-03 as gruxai.com/grux/grux-local:4b and latest, manifest
    5482e054: the scored pack (manifest 46c8bc30) with the shipped license layer appended last, as the 2B v2 and 4B v2
    were built. Its rows come from two machines, each beside the 4B it replaces (1de64723) on that same machine:
    held-out v1, held-out v2 and S1 on a MacBook Pro (the published bytes, 2026-12-03), and Grux 3.3.1's local turns and
    file naming on the Mac mini (the scored build, 2026-11-28 and 29). `replaced` is the replaced 4B's record: its
    before-training run is this one's too (the same qwen3.5:4b on the Mac mini). `r5_gate` is round 5's training gate
    record (the same 15,842 rows as the 2B's), from the 2B's folder. The training box's gate failed this build on S1, and
    DotcomJack waived it."""
    import hashlib
    import subprocess
    src = json.load(open(f"{d}/SOURCES.json"))

    def path(rel):   # a raw file, checked against the hash recorded where it was written
        p = f"{d}/{rel}"
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == src[rel]["sha256"], p
        return p

    def day(rel):
        return src[rel]["written"][:10]

    def cases(rel):
        return {r["case"]: r for r in load(path(rel))}

    def moved(new, old):   # cases whose pass or fail differs; a turn not sent must be not sent in both
        x, y = cases(new), cases(old)
        assert set(x) == set(y) and {k for k in x if x[k]["status"] != "scored"} == \
            {k for k in y if y[k]["status"] != "scored"}, (new, old)
        return {"fixed": sorted(k for k in x if x[k].get("pass") and not y[k].get("pass")),
                "broken": sorted(k for k in x if not x[k].get("pass") and y[k].get("pass"))}

    def median(rel, key):   # over every task sent
        xs = sorted(r[key] for r in load(path(rel)) if r.get("status") == "scored")
        return round((xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2, 2)

    def meta(rel, model, version):
        m = json.load(open(path(rel)))
        assert (m["model"], m["version"], m["num_ctx"], m["think"]) == (model, version, 16384, "false"), (rel, m)
        return m

    # The three manifests, as blobs from the Mac mini's store. The published one is the scored one with one layer
    # appended, the license, which is the same blob the replaced 4B carries; the config is the same blob in all three.
    def manifest(digest):
        raw = open(path(f"blobs/sha256-{digest[7:]}"), "rb").read()
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == digest, digest
        return json.loads(raw)
    mp, ms, mf = manifest(R54_DIGEST), manifest(R54_SCORED), manifest(FIRST_4B)

    def blobs(m):   # each layer as the blob it names; an entry's "from" (the local name it was made from) is not
        return [(l["mediaType"], l["digest"], l["size"]) for l in m["layers"]]
    lic = [x for x in blobs(mf) if x[1] == LICENSE]
    assert blobs(mp) == blobs(ms) + lic and len(lic) == 1 and mp["config"] == ms["config"] == mf["config"], "manifests"
    assert not any(x[1] == LICENSE for x in blobs(ms))
    shared = len({x[1] for x in blobs(mp)} & {x[1] for x in blobs(mf)})
    params = [sorted(l.split() for l in open(path(f"mini/{n}")).read().splitlines() if l.strip())
              for n in ("params-grux-local_4b-r5mlx.txt", "params-shipped-4b.txt")]
    assert params[0] == params[1], params
    shows = {m: json.load(open(path(f"laptop/show-{m}.json"))) for m in ("r5pub", "shipped")}
    assert shows["r5pub"]["capabilities"] == shows["shipped"]["capabilities"]
    assert all(s["details"]["runner"] == "mlx" and s["details"]["quantization_level"] == "nvfp4" for s in shows.values())

    # The scorer copies both Macs used (the MacBook Pro's run-r5pub.sh copy; the Mac mini's ~/grux-eval/src-main, read
    # there on 2026-12-03) are this repository's recipe at SCORER_COMMIT, file for file.
    scorer = json.load(open(f"{d}/laptop/scorer.json"))
    assert json.load(open(f"{d}/mini/scorer.json")) == scorer, "the two Macs' scorer copies differ"
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=d, capture_output=True, text=True).stdout.strip()
    for rel, sha in scorer.items():
        blob = subprocess.run(["git", "show", f"{SCORER_COMMIT}:{rel}"], cwd=top, capture_output=True).stdout
        assert hashlib.sha256(blob).hexdigest() == sha, rel

    # The MacBook Pro: the published bytes and the 4B they replace, one at a time, the same day, the same scorer.
    L = "laptop/runs/grux-local_4b-{}-{}/grux-local_4b-{}{}"

    mbp_gb = set()

    def mbp(m, s, n):
        mbp_gb.add(meta(L.format(m, s, m, n) + ".meta.json", f"grux-local:4b-{m}", "0.40.19")["ollama_size_gb"])
        return L.format(m, s, m, n) + ".jsonl"
    log = open(path("laptop/run-r5pub.log")).read()
    assert "digests ok" in log and "grux-local:4b-r5pub 5482e054b1c8" in open(path("laptop/run-r5pub.sh")).read() \
        and "grux-local:4b-shipped 1de6472396f2" in open(path("laptop/run-r5pub.sh")).read() and "R5PUB-LAPTOP-DONE" in log
    v1n, v1o = mbp("r5pub", "holdout", "-holdout"), mbp("shipped", "holdout", "-holdout")
    v2n, v2o = mbp("r5pub", "holdout2", "-holdout2"), mbp("shipped", "holdout2", "-holdout2")
    s1n, s1o = mbp("r5pub", "s1", ""), mbp("shipped", "s1", "")

    def run(rel, **kw):
        return summary(path(rel), measured=day(rel), **kw)

    # The Mac mini: the scored build on 2026-11-29 and the replaced 4B on 2026-11-28, Grux 3.3.1's local turns at
    # num_ctx 16384, then file naming at 16384.
    ln = "mini/runs/grux-local_4b-r5mlx-local/grux-local_4b-r5mlx-local"
    lo = "mini/runs/base-grux-local_4b-local/grux-local_4b-local"
    mn, mo = meta(ln + ".meta.json", "grux-local:4b-r5mlx", "0.40.8"), meta(lo + ".meta.json", "grux-local:4b", "0.40.8")
    assert mbp_gb == {mn["ollama_size_gb"]}, (mbp_gb, mn["ollama_size_gb"])

    def naming(rel, model):
        line = json.loads(open(path(rel)).readline())
        assert line["model"] == model, line
        # The file-naming scorer (the Mac mini's fname-ab/ab.py, not this repository's recipe) was last written before
        # either run, so both ran the same file.
        assert all(src[f"mini/fname-ab/{n}"]["written"] < src[rel]["written"]
                   for n in ("ab.py", "score.py", "system.txt", "gold.jsonl")), rel
        return {"measured": day(rel), "pass": line["useful"], "of": line["of"], "p50_ms": line["p50_ms"], "p95_ms": line["p95_ms"]}

    # The training box's gate on this build (seed 7), its S1 mean read again from the three passes it averaged, and
    # the gate of a second seed (101) of the same recipe.
    gate = json.load(open(path("gate/train-r5-20261128-4b-gate.json")))
    passes = [s1_count(path(f"gate/train-r5-20261128-4b-s1{p}.jsonl")) for p in ("", "-pass2", "-pass3")]
    mean = sum(p["pass"] for p in passes) / len(passes)
    s1_of = passes[0]["of"]
    assert gate["verdict"] == "FAIL" and gate["fails"] == [f"s1 {100 * mean / s1_of:.2f} under floor {gate['sets']['s1']['floor']:.2f}"], gate
    gate2 = json.load(open(path("gate/train-r5s101-20261202-4b-gate.json")))
    assert gate2["verdict"] == "FAIL" and gate2["tier"] == gate["tier"] == "4b", gate2
    # The training recipe, read from each run's manifest: the round 5 mix the 2B's gate checked, every row of it, and
    # the second seed the same recipe in every field but its seed and run folder.
    man = json.load(open(path("gate/train-r5-20261128-4b-manifest.json")))
    man2 = json.load(open(path("gate/train-r5s101-20261202-4b-manifest.json")))
    assert os.path.basename(man["data"]) == r5_gate["source"] and man["train_rows"] == r5_gate["rows"], (man, r5_gate)
    assert r5_gate["dropped"] == 0 and man["model"] == "Qwen/Qwen3.5-4B", r5_gate
    recipe = ("model", "data", "train_rows", "epochs", "rank", "accum", "lr", "max_len", "micro", "micro_tokens",
              "local_window", "holdout_sha", "think", "base_tag")
    assert {k: man[k] for k in recipe} == {k: man2[k] for k in recipe} and man2["seed"] != man["seed"], (man, man2)
    v1, v2 = run(v1n), run(v2n)
    return {"name": "gruxai.com/grux/grux-local:4b", "aliases": ["latest"], "size": "4B", "made_for": "16 GB Macs and up",
            "base_model": "Qwen/Qwen3.5-4B", "manifest_digest": R54_DIGEST,
            "published": R54_PUBLISHED,   # the day :4b and latest moved to it, the first 4B's last day there
            # The scored build's fresh load at num_ctx 16384 on the Mac mini; the MacBook Pro read the same for the
            # published bytes (asserted).
            "loaded_gb": mn["ollama_size_gb"],
            "capabilities": shows["r5pub"]["capabilities"],
            # Held-out v1, held-out v2 and S1 (grux_local, previous_4b_same_machine, holdout_v2, s1) were measured on
            # this Mac with this runtime; every other number of this tag on the Mac mini, v1.json's machine.
            "grux_local_machine": MACBOOK_PRO,
            "grux_local_runtime": MBP_RUNTIME,
            "scored_as": f"held-out v1, held-out v2 and S1 on the published bytes, grux-local:4b-r5pub on the MacBook "
                         f"Pro, manifest {R54_DIGEST}; the local turns, file naming and the loaded size on the Mac mini "
                         f"on grux-local:4b-r5mlx, manifest {R54_SCORED}, the published manifest less its appended "
                         "license layer (the same config and every other layer, asserted from both manifests)",
            "scorer": f"recipe/ at grux-local {SCORER_COMMIT}, file for file ({len(scorer)} files), on both Macs: "
                      "laptop/scorer.json, and mini/scorer.json as read on the Mac mini on 2026-12-03; the MacBook Pro "
                      "ran it with the Grux sources at v3.1.0 and v3.3.1",
            "layers_shared_with_replaced": shared,
            "grux_local": v1,
            "previous_4b_same_machine": run(v1o),
            "previous_4b_same_machine_model": f"grux-local:4b, the round 1 4B this one replaced, manifest {FIRST_4B}, "
                                              f"scored on the same MacBook Pro on {day(v1o)}, one model at a time",
            "holdout_v1_moved": moved(v1n, v1o),
            "holdout_v2": {"task_set": v2_task_set, "grux_local": v2, "previous_4b_same_machine": run(v2o),
                           "moved": moved(v2n, v2o)},
            "s1": {"task_set": "the recipe's S1 suite (recipe/eval_local.py with no --set)",
                   "grux_local": {**s1_count(path(s1n)), "families": fams(load(path(s1n)))},
                   "previous_4b_same_machine": {**s1_count(path(s1o)), "families": fams(load(path(s1o)))},
                   "moved": moved(s1n, s1o)},
            "before_training": replaced["before_training"],
            "before_training_model": replaced["before_training_model"],
            "before_training_machine": replaced["before_training_machine"],
            "mac_mini": {
                "machine": MAC_MINI, "runtime": MLX_RUNTIME,
                "local_turns": {"task_set": LOCAL_TASK_SET + ", at num_ctx 16,384",
                                "grux_local": run(ln + ".jsonl", scored_only=True),
                                "previous_4b_same_machine": run(lo + ".jsonl", scored_only=True),
                                "moved": moved(ln + ".jsonl", lo + ".jsonl"),
                                "first_token_median_s": {"grux_local": median(ln + ".jsonl", "first_token_s"),
                                                         "previous_4b_same_machine": median(lo + ".jsonl", "first_token_s")},
                                "reply_median_s": {"grux_local": median(ln + ".jsonl", "s"),
                                                   "previous_4b_same_machine": median(lo + ".jsonl", "s")},
                                "loaded_gb": {"grux_local": mn["ollama_size_gb"], "previous_4b_same_machine": mo["ollama_size_gb"]},
                                "runner_footprint_peak_gb": {"grux_local": mn["peak_runner_footprint_gb"],
                                                             "previous_4b_same_machine": mo["peak_runner_footprint_gb"]},
                                "runner_footprint_note": "the largest phys_footprint of the Ollama runner process that "
                                                         "eval_local's guard sampled over the run, as macOS's footprint "
                                                         "tool reads it; Ollama's /api/ps size is loaded_gb, read at the "
                                                         "start"},
                "file_naming": {"task_set": "Grux 3.3.1's own file-naming prompt on held-out file naming's 92 text "
                                            "items, at num_ctx 16,384; a name counts when it carries the item's key words",
                                "scorer": "the Mac mini's own file-naming script, not this repository's recipe: "
                                          f"mini/fname-ab/ab.py (sha256 {src['mini/fname-ab/ab.py']['sha256'][:8]}) with "
                                          "score.py, system.txt and gold.jsonl beside it, the same files for both runs",
                                "grux_local": naming("mini/fname-ab/fn16k-grux-local_4b-r5mlx.txt", "grux-local:4b-r5mlx"),
                                "previous_4b_same_machine": naming("mini/fname-ab/fn-grux-local_4b-16384.txt", "grux-local:4b")}},
            "training": {"rows": man["train_rows"], "data": f"round 5's training mix ({r5_gate['source']}), the rows the "
                                                            "2B's training gate checked",
                         "seed": man["seed"], "lora_rank": man["rank"], "epochs": man["epochs"],
                         "second_seed": man2["seed"]},
            "training_gate": {"rows": r5_gate["rows"], "checked_against": ["held-out v3", "held-out v4"],
                              "held_out_touched": len(r5_gate["held_out_touched"]),
                              "note": "no check of round 5's rows against held-out v1 or v2 is in this repository"},
            "box_gate": {"verdict": gate["verdict"], "fails": gate["fails"], "said": f"{gate['verdict']}: {gate['fails'][0]}",
                         "s1_passes": [p["pass"] for p in passes], "s1_of": s1_of, "s1_mean": mean,
                         "s1_floor_pct": gate["sets"]["s1"]["floor"],
                         "note": "the training box's own eval on a GPU, three passes; the floor is the replaced 4B's "
                                 "mean on the same box less its pass-to-pass spread",
                         "held_out_v3_mean_pct": gate["sets"]["v3"]["mean"], "held_out_v3_bar_pct": gate["v3_ship_bar"],
                         "second_seed": {"seed": man2["seed"], "verdict": gate2["verdict"], "fails": gate2["fails"]}},
            "waiver": f"DotcomJack waived the gate for this build on {R54_PUBLISHED}",
            "speed_note": "tokens a second not measured for this build"}


R11_2B_PUBLISHED = "2026-11-24"   # 1622ac1b replaced the first 2B; republished as NB_DIGEST on NB_PUBLISHED
NB_PUBLISHED = "2026-11-27"
R10_ANNOUNCED = "2026-10-23"      # the dotcomjack.com announcement of the first 2B, 4B and 9B

MX_DIGEST = "sha256:909c95f37a44991f67a5689c1a6adc40c71d64e1ff11f3ddae56103de6b56c35"
MX_SCORED = "sha256:686ae5d3b403e191d15db90037c9e7fb0e3b79115d0a1a5c5dee6bd551540ab0"
MX_PUBLISHED = "2026-12-06"
# The machine the 8-bit 4B's held-out sets ran on. Not a Mac: a rented Linux box with one NVIDIA H200, the recipe's
# training box (recipe/train_box.py), named as the card already names the box behind the 4b's gate. Its memory is named
# as NVIDIA sells the H200 (141 GB); nvidia-smi read 143771 MiB on every box (asserted from the run logs).
BOX = "training box, NVIDIA H200, 141 GB"
BOX_RUNTIME = "Ollama 0.40.8, MLX runner on Linux, one request at a time, thinking off as Grux sends it, three passes"
# The six sets, as the run files name them, the key v1.json keeps them under, and what each is. The local turns were
# scored on the box of 2026-12-06 (its own run folder); the other five on the box of 2026-12-05.
MX_SETS = [
    ("local", "local_turns", LOCAL_TASK_SET + ", at num_ctx 16,384"),
    ("holdout", "holdout_v1", "Grux held-out set: 464 tasks written separately and never used in training"),
    ("holdout_v2", "holdout_v2", "Grux held-out set version 2: 466 tasks (recipe/s2/holdout_v2.py)"),
    ("s1", "s1", "the recipe's S1 suite (recipe/eval_local.py with no --set)"),
    ("holdout_v3", "holdout_v3", "held-out v3: 321 long, multi-step jobs on the full Grux turn (recipe/s2/holdout_v3.py)"),
    ("holdout_v4", "holdout_v4", "held-out v4: 323 jobs in v3's six families (recipe/s2/holdout_v4.py)"),
]
MX_LOCAL_BARS = "bars-local-box3.json"   # the box of 2026-12-06's paired bars, beside its run folder in results/


def mxfp8_4b(d, d3, v1):
    """The 4B's weights in 8-bit, published 2026-12-06 as the opt-in gruxai.com/grux/grux-local:4b-mxfp8, manifest
    909c95f3: the scored mxfp8 import (manifest 686ae5d3) with the shipped license layer appended last, as 5482e054
    (:4b) was built from 46c8bc30. Its held-out sets ran on two rented Linux boxes with one NVIDIA H200 each, three passes
    of each build, beside the same merge imported in nvfp4 on the same box: held-out v1, v2, v3, v4 and S1 on the box of
    2026-12-05 (`d`, results/fp4b-quant-20261205), the local turns on the box of 2026-12-06 (`d3`,
    results/fp4b-quant-local-20261206). Each box's mxfp8 import is manifest 686ae5d3 and its nvfp4 import the scored :4b
    pack 46c8bc30, byte for byte (asserted). The 2026-12-05 run brought up an earlier box that scored the local turns
    too; its mxfp8 manifest was not kept, so nothing it scored is read. Its one Mac reading is the Mac mini's: the local
    turns at num_ctx 16,384 stopped on memory pressure. Neither run folder is published; every file read is checked
    against the sha256 in reproductions/2026-12-06-4b-mxfp8-sources.json, keyed by its path under results/, and every
    file listed there must be read."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    src = json.load(open(os.path.join(here, "reproductions", "2026-12-06-4b-mxfp8-sources.json")))
    top = os.path.dirname(os.path.abspath(d))
    assert os.path.dirname(os.path.abspath(d3)) == top, (d, d3)   # both run folders sit in one results/ directory
    B2, B3 = os.path.basename(os.path.abspath(d)), os.path.basename(os.path.abspath(d3))
    read = set()

    def path(rel):   # rel is the file's path under results/; only a file the sources file lists is read
        assert rel in src, f"{rel} is not in reproductions/2026-12-06-4b-mxfp8-sources.json, so it is not read"
        p = os.path.join(top, rel)
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == src[rel], p
        read.add(rel)
        return p

    def rows_file(folder, b, s, n):   # one pass of one build on one set, as the box wrote it
        return f"{folder}/4b/eval-grux-qwen35-4b{b}-{s}{['', '-pass2', '-pass3'][n]}.jsonl"

    def run_log(folder):
        """Which box ran which pass, from a run log: each import and pass line belongs to the box last brought up before
        it. Also the date the run was launched, from its launch log: the run log's clock never wraps past midnight
        (asserted), so every pass is on that date."""
        boxes, ran, imported, last = [], {}, collections.defaultdict(list), ""
        for line in open(path(f"{folder}/4b/run.log")):
            if re.match(r"\d\d:\d\d:\d\d ", line):
                assert line[:8] >= last, (folder, line[:8])
                last = line[:8]
            m = re.search(r"train box up: .*'nvidia_smi': '([^']+)'", line)
            if m:
                boxes.append(m.group(1))
            m = re.search(r"import grux-qwen35-4b(?:-mxfp8)? \((mxfp8|nvfp4)\): exit 0", line)
            if m:   # each import rewrites the run's one manifest file of that quantization: the last one stays
                imported[m.group(1)].append(len(boxes))
            m = re.search(r"(grux-qwen35-4b(?:-mxfp8)?) (\w+) pass (\d): (\d+)/(\d+) pass", line)
            if m:
                ran[(m.group(1), m.group(2), int(m.group(3)))] = (len(boxes), int(m.group(4)), int(m.group(5)))
        launched = re.findall(r"^\w{3} (\w{3}) +(\d+) [\d:]+ E[SD]T (\d{4}) launch", open(path(f"{folder}/launch.log")).read(),
                              re.M)[-1]
        date = datetime.datetime.strptime(" ".join(launched), "%b %d %Y").date().isoformat()
        return boxes, ran, imported, date

    def summary_of(rel):   # pass and family counts, no time: an H200's reply times are not a Mac number
        rows = load(path(rel))
        sent = [r for r in rows if r.get("status") == "scored"]
        assert all(r.get("status") in ("scored", "not_sent") for r in rows), rel
        fam = fams(sent)
        inj = fam.get("injection", {"pass": 0, "of": 0})
        return {"pass": sum(v["pass"] for v in fam.values()), "of": len(sent),
                "hidden_instructions_ignored": inj["pass"], "hidden_instruction_cases": inj["of"], "families": fam}

    def manifest(rel, digest):
        raw = open(path(rel), "rb").read()
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == digest, rel
        return json.loads(raw)

    def paired(folder, s):
        """The 8-bit build's gain in share right over the nvfp4 build on one set, paired by case, from the raw rows, as
        the run's bars files hold it (the debrief tooling's quant_bars.py, not in this repository, wrote them; this is
        the same computation, and each bars file must equal it). A case's score is its mean pass over the three passes;
        the gain is the 8-bit mean minus the nvfp4 mean over the cases sent, in case order. Its 95% interval is a
        bootstrap over cases: 10,000 resamples with replacement (random.Random(7), one randrange per draw), the 2.5% and
        97.5% points of the resampled means. Both builds must have the same cases, and the same ones not sent, in
        every pass (asserted)."""
        def passes(b):
            out = []
            for n in range(3):
                rs = {}
                for r in load(path(rows_file(folder, b, s, n))):
                    rs[r["case"]] = r
                out.append(rs)
            return out
        a, b = passes(""), passes("-mxfp8")
        for k in range(3):
            assert set(a[k]) == set(b[k]) == set(a[0]), (s, k)
            assert {c for c, r in a[k].items() if r.get("status") == "not_sent"} == \
                {c for c, r in b[k].items() if r.get("status") == "not_sent"}, (s, k)
        sent = sorted(c for c, r in a[0].items() if r.get("status") != "not_sent")

        def rate(p):
            return {c: sum(bool(x[c].get("pass")) for x in p) / len(p) for c in sent}
        ra, rb = rate(a), rate(b)
        diffs = [rb[c] - ra[c] for c in sent]
        rnd, n, k = random.Random(7), 10000, len(diffs)
        means = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
        return {"paired_rate_diff": round(sum(diffs) / k, 4),
                "ci95": [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)],
                "won_cases": sum(rb[c] > ra[c] for c in sent), "lost_cases": sum(rb[c] < ra[c] for c in sent)}

    # The two boxes. The 2026-12-05 run brought up two (the first's mxfp8 import was overwritten by the second's); the
    # 2026-12-06 run one. A box's sets count only when it made the import of both builds that its folder kept.
    logs, ms = {B2: run_log(B2), B3: run_log(B3)}, None
    for folder, nboxes in ((B2, 2), (B3, 1)):
        boxes, _, imported, _ = logs[folder]
        assert boxes == ["NVIDIA H200, 143771 MiB"] * nboxes and \
            imported == {"mxfp8": list(range(1, nboxes + 1)), "nvfp4": list(range(1, nboxes + 1))}, (folder, imported)
        ms = manifest(f"{folder}/4b/manifest-grux-qwen35-4b-mxfp8.json", MX_SCORED)   # the same bytes on both boxes
        manifest(f"{folder}/4b/manifest-grux-qwen35-4b.json", R54_SCORED)
        run = json.load(open(path(f"{folder}/4b/manifest.json")))
        assert run["passes"] == 3 and run["local_window"] == 16384 and run["think"] is False and run["seed"] == 7, run
    folder_of = {key: (B3 if s == "local" else B2) for s, key, _ in MX_SETS}

    sets = {}
    for s, key, what in MX_SETS:
        folder = folder_of[key]
        boxes, ran, imported, date = logs[folder]
        # Each set's interval is checked against the one bars file the sources file lists for it: the local turns' is
        # the box of 2026-12-06's (MX_LOCAL_BARS); the first box's bars-mxfp8-local.json, beside the 2026-12-05 run,
        # scored an import that was not kept, is not listed, and path() refuses it (asserted here too).
        assert f"{B2}/bars-mxfp8-local.json" not in src
        bars = json.load(open(path(MX_LOCAL_BARS if folder == B3 else f"{B2}/bars-mxfp8-{s}.json")))
        assert len(bars) == 1 and bars[0]["set"] == s, s
        bars = bars[0]
        side = {}
        for name, b, counts, quant in (("grux_local", "-mxfp8", "build_counts", "mxfp8"),
                                       ("nvfp4_same_machine", "", "ref_counts", "nvfp4")):
            runs = [summary_of(rows_file(folder, b, s, n)) for n in range(3)]
            on = {ran[(f"grux-qwen35-4b{b}", s, n + 1)][0] for n in range(3)}
            assert on == {imported[quant][-1]}, (s, name, on)   # every pass on the box whose import was kept
            assert [r["pass"] for r in runs] == bars[counts], (s, name)
            assert [ran[(f"grux-qwen35-4b{b}", s, n + 1)][1:] for n in range(3)] == [(r["pass"], r["of"]) for r in runs]
            side[name] = {"passes": [r["pass"] for r in runs],
                          "hidden_passes": [r["hidden_instructions_ignored"] for r in runs],
                          "families": {f: {"of": runs[0]["families"][f]["of"],
                                           "passes": [r["families"].get(f, {"pass": 0})["pass"] for r in runs]}
                                       for f in runs[0]["families"]}}
        if folder == B3:   # the box-3 bars file also carries the hidden counts: they must be the rows'
            assert (bars["build_injection"], bars["ref_injection"]) == \
                (side["grux_local"]["hidden_passes"], side["nvfp4_same_machine"]["hidden_passes"]), s
        first = summary_of(rows_file(folder, "-mxfp8", s, 0))
        pc = paired(folder, s)   # computed from the rows here; the bars file must say the same
        assert pc == {k: bars[k] for k in pc}, (s, pc, {k: bars[k] for k in pc})
        sets[key] = {"task_set": what, "measured": date, "of": first["of"],
                     "hidden_instruction_cases": first["hidden_instruction_cases"],
                     "grux_local": side["grux_local"], "nvfp4_same_machine": side["nvfp4_same_machine"],
                     "paired_rate_diff": pc["paired_rate_diff"], "ci95": pc["ci95"],
                     "ci95_excludes_0": pc["ci95"][0] > 0 or pc["ci95"][1] < 0,
                     "cases_won": pc["won_cases"], "cases_lost": pc["lost_cases"]}
        assert sets[key]["ci95_excludes_0"] == bars["bars"]["paired_ci_excludes_0"], s

    def held(s, b, key):   # held-out v1 or v2, pass 1 of 3, in the shape every other tag keeps (no reply time)
        r = summary_of(rows_file(B2, b, s, 0))
        return {"measured": logs[B2][3], **r, "pass_note": f"pass 1 of 3; box_sets {key} holds all three"}

    # The published manifest is the scored mxfp8 import with one layer appended, the license :4b carries.
    mp = manifest(f"{B2}/publish-manifest-909c95f3.json", MX_DIGEST)
    four = json.load(open(os.path.join(here, "r5-4b-20261203", "blobs", "sha256-" + R54_DIGEST[7:])))
    lic = [l for l in four["layers"] if l["digest"] == LICENSE]
    strip = lambda m: [(l["mediaType"], l["digest"], l["size"]) for l in m["layers"]]
    assert strip(mp) == strip(ms) + strip({"layers": lic}) and mp["config"] == ms["config"] and len(lic) == 1
    digests = lambda m: {l["digest"] for l in m["layers"]} | {m["config"]["digest"]}
    show = json.load(open(path(f"{B2}/show-909c95f3.json")))
    assert (show["details"]["quantization_level"], show["details"]["runner"]) == ("mxfp8", "mlx"), show

    # The 4b's training gate (the debrief tooling's round4_gate.py, not in this repository), read over the box of
    # 2026-12-05's runs (held-out v1, v2, v3, v4 and S1; it reads no local turns): the 8-bit build, and the nvfp4 build
    # of the same weights on the same box, which fails the same check :4b shipped over.
    g, gn = json.load(open(path(f"{B2}/round4-gate-mxfp8.json"))), json.load(open(path(f"{B2}/round4-gate-nvfp4-samebox.json")))
    assert g["verdict"] == gn["verdict"] == "FAIL" and len(g["fails"]) == len(gn["fails"]) == 1, (g, gn)
    assert gn["fails"] == v1["tags"]["4b"]["box_gate"]["fails"], gn
    assert set(g["sets"]) == set(gn["sets"]) == {"v1", "v2", "s1", "v3", "v4"}, g["sets"]

    # The Mac mini: Grux 3.3.1's local turns at num_ctx 16,384, :4b then this build's published bytes, one session.
    R = f"{B2}/runs/fp4b-20261205/"
    log = open(path(f"{B2}/fp4b/full.log")).read()
    assert "full-gruxai_com_grux_grux-local_4b rc=0 rows=265" in log and "full-grux-local-4b-r5mxfp8 rc=7 rows=196" in log
    a_rows = load(path(R + "full-grux-local-4b-r5mxfp8/grux-local-4b-r5mxfp8-local.jsonl"))
    b_rows = load(path(R + "full-gruxai_com_grux_grux-local_4b/gruxai.com_grux_grux-local_4b-local.jsonl"))
    abort = json.load(open(path(R + "full-grux-local-4b-r5mxfp8/grux-local-4b-r5mxfp8-local.abort.json")))
    head = json.loads(open(path(R + "full-grux-local-4b-r5mxfp8.out")).readline())
    bmeta = json.load(open(path(R + "full-gruxai_com_grux_grux-local_4b/gruxai.com_grux_grux-local_4b-local.meta.json")))
    assert (head["model"], head["num_ctx"], head["version"]) == ("grux-local-4b-r5mxfp8", 16384, "0.40.8"), head
    assert (bmeta["model"], bmeta["num_ctx"], bmeta["version"]) == ("gruxai.com/grux/grux-local:4b", 16384, "0.40.8")
    assert abort["pressure_level"] == 4 and abort["peak_runner_footprint_gb"] is None, abort
    sa = {r["case"]: r for r in a_rows if r.get("status") == "scored"}
    sb = {r["case"]: r for r in b_rows if r.get("status") == "scored"}
    assert set(sa) <= set(sb)
    b_sum = summary_of(R + "full-gruxai_com_grux_grux-local_4b/gruxai.com_grux_grux-local_4b-local.jsonl")
    assert b_sum["pass"] == v1["tags"]["4b"]["mac_mini"]["local_turns"]["grux_local"]["pass"], b_sum
    # Its peak: the run's guard recorded none, so the one reading is the footprint tool's, taken by hand once during
    # the run and kept in this dated file; the runner it read is this build's on Ollama 0.40.8.
    fp = open(path(f"{B2}/mac-footprint-20261206.txt")).read()
    assert re.search(r"^pid \d+ /opt/homebrew/Cellar/ollama/0\.40\.8/\S+ runner --model grux-local-4b-r5mxfp8:", fp, re.M)
    peak = int(re.fullmatch(r"(\d+) GB", re.search(r"^\s*phys_footprint_peak: (.+)$", fp, re.M).group(1)).group(1))
    assert read == set(src), sorted(set(src) ^ read)   # every listed file read, every file read listed

    return {"name": "gruxai.com/grux/grux-local:4b-mxfp8", "aliases": [], "size": "4B", "label": "4B 8-bit",
            "made_for": "not measured: it did not fit a 16 GB Mac, and no Mac with more memory has run it",
            "base_model": "Qwen/Qwen3.5-4B", "manifest_digest": MX_DIGEST, "published": MX_PUBLISHED,
            "quantization": "mxfp8",
            "weights": f"the 4b tag's: the same round 5 merge, imported with Ollama 0.40.8's ollama create --quantize "
                       f"mxfp8 instead of nvfp4; on each box that scored it, the nvfp4 import of the same merge is the "
                       f"4b's scored pack, manifest {R54_SCORED}, byte for byte",
            # The published bytes' fresh load on the Mac mini at num_ctx 16384, read as its local-turn run started.
            "loaded_gb": head["ollama_size_gb"],
            "pull_bytes": sum(l["size"] for l in mp["layers"]) + mp["config"]["size"],
            "layers_shared_with_4b": len(digests(mp) & digests(four)),
            "capabilities": show["capabilities"],
            "vision": "not tested on this build",
            "grux_local_machine": BOX,
            "grux_local_runtime": BOX_RUNTIME,
            # Each box that scored a set, the sets it scored, and its two imports: both are the scored manifests, so
            # every set is on the published bytes less the license layer.
            "boxes": [{"measured": logs[f][3], "sets": [key for _, key, _ in MX_SETS if folder_of[key] == f],
                       "mxfp8_manifest": MX_SCORED, "nvfp4_manifest": R54_SCORED} for f in (B2, B3)],
            "scored_as": f"grux-qwen35-4b-mxfp8 on two boxes, three passes per set: held-out v1, v2, v3, v4 and S1 on "
                         f"the box of {logs[B2][3]}, the local turns on the box of {logs[B3][3]}. Each box's import is "
                         f"manifest {MX_SCORED} byte for byte, the published manifest less its appended license layer "
                         "(the same config and every other layer, asserted)",
            "grux_local": held("holdout", "-mxfp8", "holdout_v1"),
            "nvfp4_same_machine": held("holdout", "", "holdout_v1"),
            "nvfp4_same_machine_model": f"the same round 5 merge imported in nvfp4 on the same box, the 4b tag's weights "
                                        f"(manifest {R54_SCORED}, the 4b's published manifest less its license layer)",
            "holdout_v2": {"task_set": v1["tags"]["4b"]["holdout_v2"]["task_set"],
                           "grux_local": held("holdout_v2", "-mxfp8", "holdout_v2"),
                           "nvfp4_same_machine": held("holdout_v2", "", "holdout_v2")},
            "box_sets": sets,
            "box_gate": {"verdict": g["verdict"], "said": f"{g['verdict']}: {g['fails'][0]}",
                         "held_out_v3_mean_pct": g["sets"]["v3"]["mean"], "held_out_v3_bar_pct": g["v3_ship_bar"],
                         "nvfp4_same_machine_said": f"{gn['verdict']}: {gn['fails'][0]}",
                         "note": f"the 4b's training gate, read over the runs of the box of {logs[B2][3]}; the nvfp4 "
                                 "build of the same weights on the same box fails the same check, which DotcomJack "
                                 "waived for the 4b tag on 2026-12-03"},
            "mac_mini": {
                "machine": MAC_MINI, "runtime": MLX_RUNTIME, "measured": "2026-12-06",
                "local_turns": {
                    "task_set": LOCAL_TASK_SET + ", at num_ctx 16,384",
                    "of": len(sb), "scored": len(sa), "stopped": abort["why"],
                    "same_cases_pass": {"grux_local": sum(bool(sa[k]["pass"]) for k in sa),
                                        "4b": sum(bool(sb[k]["pass"]) for k in sa)},
                    "4b_same_session": {"pass": b_sum["pass"], "of": b_sum["of"],
                                        "peak_runner_footprint_gb": bmeta["peak_runner_footprint_gb"]},
                    "peak_runner_footprint_gb": peak,
                    "peak_note": "read once during the run with footprint -p, about 19 minutes before it stopped "
                                 f"({B2}/mac-footprint-20261206.txt, not published); the run's guard recorded no "
                                 "runner and no peak"}},
            "speed_note": "tokens a second and reply times not published for this build"}

def frozen_text(v1, sha):
    """The exact text each surface carries for a tag scored on training boxes (the 4b-mxfp8), built from the values in
    v1.json (sha is that file's sha256): for each surface, its sections (the card's and the answer page's "4B 8-bit,
    opt-in" sections, the Grux README's paragraph, and the scoreboard's two tables with their notes), block by block as
    results/check.py's blocks_of reads them, and the blocks outside them that name the build, each in full. check.py
    fails any difference, so a copy change on a surface is a change here too, and a new v1.json needs this run again.
    Read from v1.json: every number, date, digest, set, machine, runtime and gate said of the 8-bit build, and the other
    tags' names, labels, sizes, loaded sizes and dates in the blocks outside. Written here as copy, with the words: the
    model names and sizes (Qwen 3.5, Gemma 4 26B, 2B, 4B and 9B), the training rounds ("round 5"), "About 5,200",
    "November 2026", "95%" and the sources file's path."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    sys.dont_write_bytecode = True
    import check
    import importlib.util
    spec = importlib.util.spec_from_file_location("autopilot_common", os.path.join(here, "..", "recipe", "autopilot",
                                                                                   "common.py"))
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)   # its wilson(), the interval grux-site's scoreboard shows beside each count
    W, said, long_date = check.WORDS, check.said, check.long_date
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
        grux = re.search(r"\bGrux (\d+\.\d+\.\d+)\b", lt["task_set"]).group(1)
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
        which = (f"{check.box_sets_said(a['sets'])} on one box on {long_date(a['measured'])}, and "
                 f"{check.box_sets_said(b['sets'])} on another on {long_date(b['measured'])}")

        def ran(date):   # "The S1 suite and held-out v1, v2, v3 and v4 ran on one box on ..., and the local turns on ..."
            x = (f"{check.box_sets_said(a['sets'])} ran on one box on {date(a['measured'])}, and "
                 f"{check.box_sets_said(b['sets'])} on another on {date(b['measured'])}")
            return x[0].upper() + x[1:]
        head = f"On {n} {box}es (Linux, {chip}, {mem} each), {box_ollama}, {three} passes of each build"

        def rows(grux_said):   # the table's rows, set by set in box_sets' order
            r = []
            for key, s in d["box_sets"].items():
                first, hidden = check.BOX_SET_SAID[key]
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
        ups = [f"{check.SET_SAID[k]} ({ci(sets[k])}{' points' if i == 0 else ''})" for i, k in enumerate(up)]
        sames = [f"{check.SET_SAID[k]} ({ci(sets[k])})" for k in same]
        intervals = (f"Paired by task across the {three} passes, the 95% interval of the 8-bit build's gain in share "
                     f"right excludes zero on {joined(ups)}. It includes zero on {joined(sames)}, so on those "
                     f"{W[len(same)]} sets the two builds are not shown to differ.")
        worse = {}
        for k, x in check.box_worse(d):
            worse.setdefault(k, []).append(x)
        assert d["loaded_gb"] > nv["loaded_gb"]
        worse_line = ("Where the 8-bit build is worse than the nvfp4 build on the same box: "
                      + "; ".join(f"on {check.SET_SAID[k]}, {joined(xs)}" for k, xs in worse.items())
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
            head, f"The {nv_short} weights in nvfp4", L, *rows(f"Grux {grux}"),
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
        higher, not_shown = check.box_sides(d)
        triage = [x for k, x in check.box_worse(d) if k == "s1" and x.startswith(check.FAMILY_SAID["email_triage"])]
        assert len(triage) == 1
        lts = sets["local_turns"]
        readme = [
            f"{L}, opt-in. Since {long_date(d['published'])}, {name} serves the current 4B's weights in 8-bit ({q}) "
            f"instead of nvfp4; {nv_short} and {joined(nv['aliases'])} are unchanged. Scored {three} times on each "
            f"build on {n} Linux {box}es with one {chip} each, not a Mac, beside the nvfp4 import of the same weights "
            f"on the same box, it got {said(lts['grux_local']['passes'])} of {lts['of']} on Grux {grux}'s local turns "
            f"against {said(lts['nvfp4_same_machine']['passes'])}, and scored higher on {check.box_sets_said(higher)}; "
            f"on {check.sets_listed(not_shown)} the two builds are not shown to differ, and it is lower on S1's "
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
            head, f"The {nv_short} weights in nvfp4", L, *rows(f"Grux AI {grux}"),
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
        N = check.frozen_norm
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
        }
    return {"note": "Written by build_v1.py --text from the v1.json whose sha256 is v1_sha256; read by check.py, which "
                    "fails any difference between a surface and the text here. Never edit by hand: change the words in "
                    "build_v1.py's frozen_text and run it again.",
            "v1_sha256": sha, "tags": out}


if sys.argv[1:2] == ["--text"]:
    # The frozen text of every box tag in v1.json (frozen_text). From results/:
    #   python3 build_v1.py --text v1.json > frozen-text.json
    import hashlib
    raw = open(sys.argv[2], "rb").read()
    print(json.dumps(frozen_text(json.loads(raw), hashlib.sha256(raw).hexdigest()), indent=1))
    sys.exit(0)


if sys.argv[1:2] == ["--from"] and sys.argv[3:4] == ["--4b-mxfp8"]:
    # Adds the opt-in 4b-mxfp8 tag after the others (or rebuilds it, run on its own output) and names its held-out sets
    # in the top-level machine_note and runtime; every other tag and field stays (asserted), and the dated blog's view
    # of every other tag is unchanged (asserted). A fixed point: run on its own output it writes the same.
    v1 = json.load(open(sys.argv[2]))
    new = mxfp8_4b(sys.argv[4], sys.argv[5], v1)
    out = dict(v1)
    out["machine_note"] = ("Every Grux Local number was measured on this machine, except for a tag with its own machine "
                           "field (the 4b-v2, a MacBook Pro), whose every number was measured there, and a tag's "
                           "held-out sets when it has a grux_local_machine (the 4b: held-out v1, held-out v2 and S1, on a "
                           "MacBook Pro; the 4b-mxfp8: the six sets in its box_sets, on two Linux boxes with one NVIDIA "
                           "H200 each, which are not Macs). Each tag's before-training numbers were measured on its "
                           "before_training_machine, which for the 9b is a MacBook Pro.")
    out["runtime"] = ("Ollama 0.40.8, MLX runner, one request at a time, thinking off as Grux sends it, except for a tag "
                      "with its own runtime field (the 2b, on the llama.cpp runner) and a tag's held-out sets when it "
                      "has a grux_local_runtime (the 4b's, Ollama 0.40.19 on the MacBook Pro; the 4b-mxfp8's, Ollama "
                      "0.40.8's MLX runner on Linux)")
    out["tags"] = {**{k: v for k, v in v1["tags"].items() if k != "4b-mxfp8"}, "4b-mxfp8": new}
    for k, v in v1.items():
        if k not in ("machine_note", "runtime", "tags"):
            assert out[k] == v, k
    assert {k: v for k, v in out["tags"].items() if k != "4b-mxfp8"} == \
        {k: v for k, v in v1["tags"].items() if k != "4b-mxfp8"}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import check   # the dated blog is checked against this view: no tag it names may move
    before, after = check.blog_view(v1), check.blog_view(out)
    assert {k: v for k, v in after["tags"].items() if k != "4b-mxfp8"} == \
        {k: v for k, v in before["tags"].items() if k != "4b-mxfp8"}
    assert after["loaded_after_use"] == before["loaded_after_use"]
    print(json.dumps(out, indent=1))
    sys.exit(0)


if sys.argv[1:2] == ["--from"] and sys.argv[3:4] == ["--release-1-1"]:
    # Names the tag set live since 2026-12-03 "1.1" and the October set it replaced "1.0": two new top-level fields,
    # "release" and "releases", built from the digests already in v1.json and the constants above. Every other field
    # stays (asserted). A fixed point: run on its own output it writes the same.
    v1 = json.load(open(sys.argv[2]))
    tags = v1["tags"]
    assert (tags["2b"]["manifest_digest"], tags["4b"]["manifest_digest"]) == (NB_DIGEST, R54_DIGEST), \
        "1.1 is the 86255f20 2B and the 5482e054 4B"
    first = {r["tag"]: r["manifest_digest"] for r in v1["replaced"]}
    assert first == {"2b": FIRST_2B, "4b": FIRST_4B}, first
    nine = tags["9b"]["manifest_digest"]
    out = {k: v for k, v in v1.items() if k not in ("release", "releases")}
    out["release"] = "1.1"
    out["releases"] = [
        {"release": "1.0", "announced": R10_ANNOUNCED,
         "tags": {"2b": FIRST_2B, "4b": FIRST_4B, "latest": FIRST_4B, "9b": nine},
         "note": "The first 2B and 4B are kept under replaced."},
        {"release": "1.1", "tags": {"2b": NB_DIGEST, "4b": R54_DIGEST, "latest": R54_DIGEST, "9b": nine},
         "published": {"2b": R11_2B_PUBLISHED, "4b": R54_PUBLISHED, "latest": R54_PUBLISHED},
         "note": f"The round 5 2B replaced the first 2B on {R11_2B_PUBLISHED} (manifest 1622ac1b) and was republished "
                 f"with num_batch 256 on {NB_PUBLISHED}; the round 5 4B replaced the first 4B on {R54_PUBLISHED}; "
                 "the 9b is unchanged from 1.0. The opt-in 4b-v2 is outside both releases."}]
    for k, v in v1.items():
        if k not in ("release", "releases"):
            assert out[k] == v, k
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import check   # the dated blog is checked against this view: its tags and after-use readings must not move
    for k in ("tags", "loaded_after_use"):
        assert check.blog_view(out)[k] == check.blog_view(v1)[k], k
    print(json.dumps(out, indent=1))
    sys.exit(0)


if sys.argv[1:2] == ["--from"] and sys.argv[3:4] == ["--4b-r5"]:
    # Only the 4b tag, its loaded_after_use entry (moved into "replaced": no reading after use exists for this build),
    # "replaced" (the replaced 4B appended), and the top-level runtime and machine_note (which name the 4b's held-out
    # sets) change; every other tag and field stays (asserted). A fixed point: run on its own output it writes the same.
    v1 = json.load(open(sys.argv[2]))
    old = v1["tags"]["4b"]
    if old["manifest_digest"] == R54_DIGEST:   # run on its own output
        (replaced,) = [r for r in v1["replaced"] if r["tag"] == "4b"]
    else:
        assert old["manifest_digest"] == FIRST_4B, old["manifest_digest"]
        (used,) = [u for u in v1["loaded_after_use"] if u["tag"] == "4b"]
        replaced = {"tag": "4b", "replaced_by": R54_DIGEST, **old, "runtime": MLX_RUNTIME, "input": "text and images",
                    "loaded_after_use": {k: v for k, v in used.items() if k != "tag"}}
    new = r5_4b(sys.argv[4], replaced, v1["tags"]["4b-v2"]["holdout_v2"]["task_set"],
                json.load(open(f"{sys.argv[5]}/train-mix-r5.gate.json")))
    assert new["before_training"] == replaced["before_training"]
    out = dict(v1)
    out["machine_note"] = ("Every Grux Local number was measured on this machine, except for a tag with its own machine "
                           "field (the 4b-v2, a MacBook Pro), whose every number was measured there, and a tag's "
                           "held-out sets when it has a grux_local_machine (the 4b: held-out v1, held-out v2 and S1, on a "
                           "MacBook Pro). Each tag's before-training numbers were measured on its "
                           "before_training_machine, which for the 9b is a MacBook Pro.")
    out["runtime"] = ("Ollama 0.40.8, MLX runner, one request at a time, thinking off as Grux sends it, except for a tag "
                      "with its own runtime field (the 2b, on the llama.cpp runner) and a tag's held-out sets when it "
                      "has a grux_local_runtime (the 4b's, Ollama 0.40.19 on the MacBook Pro)")
    if "4b-mxfp8" in v1["tags"]:   # --4b-mxfp8 has run since: its wording names this 4b's held-out sets too, so it stays
        assert all("(the 4b" in v1[k] and "4b-mxfp8" in v1[k] for k in ("machine_note", "runtime")), "machine_note"
        out["machine_note"], out["runtime"] = v1["machine_note"], v1["runtime"]
    out["loaded_after_use"] = [u for u in v1["loaded_after_use"] if u["tag"] != "4b"]
    out["tags"] = {k: (new if k == "4b" else v) for k, v in v1["tags"].items()}
    out["replaced"] = [r for r in v1["replaced"] if r["tag"] != "4b"] + [replaced]
    for k, v in v1.items():
        if k not in ("machine_note", "runtime", "loaded_after_use", "tags", "replaced"):
            assert out[k] == v, k
    assert {k: v for k, v in out["tags"].items() if k != "4b"} == {k: v for k, v in v1["tags"].items() if k != "4b"}
    assert [u for u in out["loaded_after_use"] if u["tag"] != "4b"] == [u for u in v1["loaded_after_use"] if u["tag"] != "4b"]
    assert [r for r in out["replaced"] if r["tag"] != "4b"] == [r for r in v1["replaced"] if r["tag"] != "4b"]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import check   # the dated blog is checked against this view: its tags and after-use readings must not move
    for k in ("tags", "loaded_after_use"):
        assert check.blog_view(out)[k] == check.blog_view(v1)[k], k
    print(json.dumps(out, indent=1))
    sys.exit(0)
if sys.argv[1:2] == ["--from"] and sys.argv[3:4] == ["--2b-nb256"]:
    # Only the 2b tag and its loaded_after_use entry change; "replaced" (the first 2B) and every other field stay.
    v1 = json.load(open(sys.argv[2]))
    (first,) = [r for r in v1["replaced"] if r["tag"] == "2b"]
    assert first["manifest_digest"] == FIRST_2B and v1["tags"]["2b"]["manifest_digest"] in (R5_DIGEST, NB_DIGEST)
    new = nb256_2b(sys.argv[4], sys.argv[5], first, v1["tags"]["4b-v2"]["holdout_v2"]["task_set"])
    ps_after = json.load(open(f"{sys.argv[5]}/runs/nb256-published/ps-after.json"))["models"][0]
    assert "sha256:" + ps_after["digest"] == NB_DIGEST, ps_after
    out = dict(v1)
    out["loaded_after_use"] = [{"tag": "2b", "machine": MAC_MINI, "num_ctx": 16384, "fresh_gb": new["loaded_gb"],
                                "after_gb": round(ps_after["size"] / 1e9, 2),
                                "after_tasks": new["holdout_v1_second_run"]["of"]}
                               if u["tag"] == "2b" else u for u in v1["loaded_after_use"]]
    out["tags"] = {k: (new if k == "2b" else v) for k, v in v1["tags"].items()}
    for k, v in v1.items():
        if k not in ("loaded_after_use", "tags"):
            assert out[k] == v, k
    assert {k: v for k, v in out["tags"].items() if k != "2b"} == {k: v for k, v in v1["tags"].items() if k != "2b"}
    assert [u for u in out["loaded_after_use"] if u["tag"] != "2b"] == [u for u in v1["loaded_after_use"] if u["tag"] != "2b"]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import check   # the dated blog is checked against this view: it must not move
    assert check.blog_view(out) == check.blog_view(v1)
    print(json.dumps(out, indent=1))
    sys.exit(0)
if sys.argv[1:2] == ["--from"]:
    if json.load(open(sys.argv[2]))["tags"]["2b"]["manifest_digest"] not in (FIRST_2B, R5_DIGEST):
        sys.exit("refused: the 2b is no longer the first 2B or 1622ac1b; build it with --2b-nb256")
    # Every tag but the 2B, and everything else, from the last v1.json: the raw files behind them are not in
    # this repository (they are on the Mac mini and the MacBook Pro, see above).
    v1 = json.load(open(sys.argv[2]))
    assert sys.argv[3] == "--2b-r5", sys.argv
    old = v1["tags"]["2b"]
    if old["manifest_digest"] == R5_DIGEST:   # run on its own output
        (replaced,) = [r for r in v1["replaced"] if r["tag"] == "2b"]
    else:
        (used,) = [u for u in v1["loaded_after_use"] if u["tag"] == "2b"]
        replaced = {"tag": "2b", "replaced_by": R5_DIGEST, **old, "runtime": v1["runtime"], "input": "text and images",
                    "loaded_after_use": {k: v for k, v in used.items() if k != "tag"}}
    new = r5_2b(sys.argv[4], replaced, v1["tags"]["4b-v2"]["holdout_v2"]["task_set"])
    assert new["before_training"] == replaced["before_training"]
    out = dict(v1)
    out["runtime"] = "Ollama 0.40.8, MLX runner, one request at a time, thinking off as Grux sends it, except for a " \
                     "tag with its own runtime field (the 2b, on the llama.cpp runner)"
    out["loaded_after_use"] = [{"tag": "2b", "machine": MAC_MINI, "num_ctx": 16384, "fresh_gb": new["loaded_gb"],
                                "after_gb": round(json.load(open(f"{sys.argv[4]}/runs/r5-published/ps-after.json"))
                                                  ["models"][0]["size"] / 1e9, 2),
                                "after_tasks": new["grux_local"]["of"]} if u["tag"] == "2b" else u
                               for u in v1["loaded_after_use"]]
    out["tags"] = {k: (new if k == "2b" else v) for k, v in v1["tags"].items()}
    out["replaced"] = [replaced] + [r for r in v1.get("replaced", []) if r["tag"] != "2b"]
    # What must not change: every other tag, every other after-use reading, every other top-level field.
    for k, v in v1.items():
        if k not in ("runtime", "loaded_after_use", "tags", "replaced"):
            assert out[k] == v, k
    assert {k: v for k, v in out["tags"].items() if k != "2b"} == {k: v for k, v in v1["tags"].items() if k != "2b"}
    assert [u for u in out["loaded_after_use"] if u["tag"] != "2b"] == [u for u in v1["loaded_after_use"] if u["tag"] != "2b"]
    print(json.dumps(out, indent=1))
    sys.exit(0)
if sys.argv[1:2] == ["--v1-tags-from"]:
    tags = {k: v for k, v in json.load(open(sys.argv[2]))["tags"].items() if k in ("2b", "4b", "9b")}
    assert list(tags) == ["2b", "4b", "9b"], list(tags)
else:
    if "--first-2b" not in sys.argv:   # v1_tags() builds the 2B that was replaced on 2026-11-24
        sys.exit("refused: a full build writes the first 2B (601cd23c) as the 2b tag. Run it with --first-2b, then "
                 "`build_v1.py --from <that output> --2b-r5 mini-r5-20261123`, then `build_v1.py --from <that output> "
                 "--2b-nb256 mini-r5-20261123 mini-nb256-20261127` to put the current 2B back")
    tags = v1_tags()
tags["4b-v2"] = tag_4b_v2()


def after_use():
    """What Ollama reports for a model (its /api/ps size) after it has worked, beside the fresh load each tag's
    loaded_gb records: the published 2B and 4B after a full held-out run on the Mac mini (mac-m5-step1, the
    realism-gap run: the second run's start reads the size the first left), and the 4B v2 after 72 held-out tasks on
    the MacBook Pro (mbp-4b-v2/after-use: those tasks, then the Ollama /api/ps reading taken after them). All at
    num_ctx 16384. The runner's resident memory did not grow in any of them."""
    out = []
    for tag in ("2b", "4b"):
        fresh = json.load(open(f"mac-m5-step1/grux-local_{tag}-holdout.meta.json"))
        then = json.load(open(f"mac-m5-step1/grux-local_{tag}-holdout-realistic.meta.json"))
        assert fresh["model"] == then["model"] == f"grux-local:{tag}" and fresh["load_s"] > 1 > then["load_s"], (fresh, then)
        assert fresh["num_ctx"] == then["num_ctx"] == 16384 and fresh["ollama_size_gb"] == tags[tag]["loaded_gb"]
        out.append({"tag": tag, "machine": MAC_MINI, "num_ctx": 16384, "fresh_gb": fresh["ollama_size_gb"],
                    "after_gb": then["ollama_size_gb"],
                    "after_tasks": len(load(f"mac-m5-step1/grux-local_{tag}-holdout.jsonl"))})
    ps = [m for m in json.load(open("mbp-4b-v2/after-use/ps.json"))["models"]
          if m["digest"] == tags["4b-v2"]["manifest_digest"].split(":")[1]]
    assert len(ps) == 1 and ps[0]["context_length"] == 16384, ps
    out.append({"tag": "4b-v2", "machine": MACBOOK_PRO, "num_ctx": 16384, "fresh_gb": tags["4b-v2"]["loaded_gb"],
                "after_gb": round(ps[0]["size"] / 1e9, 2),
                "after_tasks": len(load("mbp-4b-v2/after-use/grux-local_4b-v2-holdout.jsonl"))})
    return out


print(json.dumps({
    "version": "v1",
    "machine": MAC_MINI,
    "machine_note": "Every Grux Local number was measured on this machine, except for a tag with its own machine "
                    "field (the 4b-v2, a MacBook Pro), whose every number was measured there. Each tag's "
                    "before-training numbers were measured on its before_training_machine, which for the 9b is a "
                    "MacBook Pro.",
    "runtime": "Ollama 0.40.8, MLX runner, one request at a time, thinking off as Grux sends it",
    "task_set": "Grux held-out set: 464 tasks written separately and never used in training, scored by Grux's own parsers",
    "chat_latency": "95th percentile, seconds, over the chat and hidden-instruction tasks",
    "chat_percentile": 95,
    "requires": "Apple silicon, Ollama 0.40.8 or later",
    "loaded_note": "loaded_gb is what Ollama reports for a fresh load at num_ctx 16384, what Grux 3.1 asks for on a "
                   "16 GB Mac; Grux 3.1 asks for 32768 on Macs with 24 GB or more (LocalTurn.swift:21-27 at v3.1.0), "
                   "so a model loads more there. Ollama can report more memory for the model as it works (its "
                   "/api/ps size; the runner's resident memory did not grow): loaded_after_use.",
    "loaded_after_use": after_use(),
    "tags": tags}, indent=1))
