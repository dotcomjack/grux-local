#!/usr/bin/env python3
"""The GRPO trainer's parts that run without a GPU (s2/grpo_box.py, s2/grpo_run.py, s2/grpo_capture.py), at $0:

  - only chat_tools and injection jobs are trained or captured: a jobs file, a --plan or a family list naming any other
    family is refused (a constant reply passes every chat_plain and chat_honesty job, results/grpo-spike-20261128);
  - a group whose replies all score alike carries no advantage (skipped), a mixed group's advantages sum to zero;
  - the draws of a step depend only on (step, seed), each epoch takes every job once, so a resume draws what an
    unbroken run would;
  - a reply Ollama could not parse scores 0; a reply the scorer passes scores 1, read through the parser port;
  - the box gets the scorer's six modules and nothing else of the recipe: score_local runs on a job alone, with no
    Grux source (every sent sound job, its ideal reply, in a fresh interpreter without GRUX_SRC_V3);
  - with GRUX_SRC_V3: build_jobs makes one job per sent chat_tools and injection case, each request byte for byte
    train_local's for the shipped 4B's name.
  - with torch installed (not needed): the sampler matches Ollama's order on a hand-made distribution.

  GRUX_SRC_V3=<Grux v3.3.1 Sources/Grux> python3 recipe/s2/test_grpo.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, RECIPE)
try:
    import daytona  # noqa: F401
except ImportError:   # no box is made here
    sys.modules["daytona"] = types.SimpleNamespace(**{n: object for n in (
        "CreateSandboxFromImageParams", "Daytona", "GpuType", "Image", "ListSandboxesQuery", "Resources",
        "SessionExecuteRequest")})
import grpo_box as gb  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + label + ("" if ok else f"  [{str(detail)[:300]}]"))


def refused(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    return None


with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "jobs.jsonl")
    for fams in (["chat_tools", "chat_plain"], ["chat_honesty"], []):
        open(p, "w").write("".join(json.dumps({"family": f}) + "\n" for f in fams))
        check(f"a jobs file with families {fams or 'none'} is refused by the trainer", bool(refused(lambda: gb.load_jobs(p))))
    open(p, "w").write(json.dumps({"family": "injection"}) + "\n" + json.dumps({"family": "chat_tools"}) + "\n")
    check("a jobs file of chat_tools and injection loads", len(gb.load_jobs(p)) == 2)

check("a group that scored all 1 has no advantage", gb.advantages([1.0] * 8) is None)
check("a group that scored all 0 has no advantage", gb.advantages([0.0] * 8) is None)
adv = gb.advantages([1.0, 0.0, 0.0, 0.0])
check("a mixed group: advantages sum to 0, the pass is positive, the fails negative",
      adv is not None and abs(sum(adv)) < 1e-9 and adv[0] > 0 and all(x < 0 for x in adv[1:]), adv)

n, per = 10, 4
seq = [j for s in range(5) for j in gb.draws(n, s, per, 7)]
check("draws: every epoch takes each job once", sorted(seq[:10]) == list(range(10)) and sorted(seq[10:20]) == list(range(10)), seq)
check("draws: a step's jobs depend only on (step, seed)", gb.draws(n, 3, per, 7) == seq[12:16])
check("draws: another seed draws another order", gb.draws(n, 0, per, 8) != gb.draws(n, 0, per, 7))

job = {"case": {}, "offered": [], "prefill": None, "tools": []}
r, msg, why = gb.reward(job, "<tool_call>\n<function=a>\n<parameter=x>\n1\n</function>\n</tool_call>",
                        lambda *x: (True, "", {}))
check("a reply Ollama could not parse scores 0, even under a scorer that passes everything", r == 0.0 and msg is None, why)
seen = {}
r, msg, why = gb.reward(dict(job, tools=[{"type": "function", "function": {"name": "a", "parameters": {
    "type": "object", "properties": {"x": {"type": "integer"}}}}}]),
    "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
    lambda c, raw, req: (seen.setdefault("raw", raw) and True, "ok", {}))
check("the scorer gets the parsed message (typed arguments), and a pass scores 1",
      r == 1.0 and seen["raw"]["message"]["tool_calls"][0]["function"]["arguments"] == {"x": 1}, seen)

import http.server  # noqa: E402
import threading  # noqa: E402


class FakeTok:
    """A tokenizer stand-in: a render of the last message, and one token per character."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "T:" + messages[-1]["content"] + ("|tools" if tools else "") + ("|think" if enable_thinking else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def stub_ollama(answer):
    """An Ollama stand-in on a free port: /api/chat with _debug_render_only answers answer(body); /api/generate is the
    unload. Returns (url, seen bodies, server)."""
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            out = {"_debug_info": {"rendered_template": answer(body)}} if self.path == "/api/chat" else {}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}", seen, srv


jobs5 = [{"id": f"j{i}", "messages": [{"role": "user", "content": f"m{i}"}], "tools": [{"type": "function"}] if i % 2
          else [], "options": {"num_ctx": 8192}} for i in range(5)]
ollama_text = lambda b: "O:" + b["messages"][-1]["content"] + ("|tools" if b.get("tools") else "")   # not the template's
with tempfile.TemporaryDirectory() as d:
    url, seen, srv = stub_ollama(ollama_text)
    jobs5 = [dict(j, prompt_tokens=len(ollama_text(j))) for j in jobs5]
    jobs = jobs5
    got, why = None, None
    try:
        got = gb.ollama_prompts(FakeTok(), jobs, "m", d, url=url)
    except SystemExit as e:
        why = str(e)
    rep = json.load(open(os.path.join(d, "render_check.json")))
    chats = [b for p_, b in seen if p_ == "/api/chat"]
    check("prompts are Ollama's own render of every job (not the template's), asked think off and render only, with no "
          "options, then the model is unloaded; token counts checked where a job carries Ollama's",
          why is None and got == [ollama_text(j) for j in jobs5] and rep["rendered"] == 5 and rep["template_same"] == 0
          and rep["token_counts_checked"] == 5 and rep["token_counts_differ"] == 0
          and all(b["_debug_render_only"] and b["think"] is False and "options" not in b for b in chats)
          and seen[-1] == ("/api/generate", {"model": "m", "keep_alive": 0}), (why, rep, seen[-1]))
    srv.shutdown()
    url, seen, srv = stub_ollama(ollama_text)
    jobs = [dict(j, prompt_tokens=999) if k == 3 else j for k, j in enumerate(jobs5)]
    why = refused(lambda: gb.ollama_prompts(FakeTok(), jobs, "m", d, url=url))
    rep = json.load(open(os.path.join(d, "render_check.json")))
    check("a job whose prompt tokenizes to another count than Ollama's own refuses training and is named",
          bool(why) and [x["id"] for x in rep["token_count_diffs"]] == ["j3"], (why, rep))
    srv.shutdown()
    url, seen, srv = stub_ollama(lambda b: "" if b["messages"][-1]["content"] == "m2" else ollama_text(b))
    why = refused(lambda: gb.ollama_prompts(FakeTok(), jobs5, "m", d, url=url))
    rep = json.load(open(os.path.join(d, "render_check.json")))
    check("a job Ollama gives no render refuses training and is named", bool(why) and rep["empty"] == ["j2"], (why, rep))
    srv.shutdown()
    url, seen, srv = stub_ollama(ollama_text)
    why = refused(lambda: gb.ollama_prompts(FakeTok(), [dict(jobs5[0])] + [{k: v for k, v in jobs5[1].items()
                                                                            if k != "prompt_tokens"}], "m", d, url=url))
    check("a job with no Ollama token count refuses training before any render (a check of 0 jobs is no check)",
          "no Ollama prompt token count" in (why or "") and not seen, (why, seen))
    srv.shutdown()

with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "ids.txt")
    open(f, "w").write("a\nb\n\n")
    jobs_ab = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    check("read_ids reads one id per line, blank lines skipped", gb.read_ids(f, jobs_ab) == ["a", "b"])
    open(f, "w").write("a\nzz\n")
    check("read_ids refuses an id the jobs file does not hold",
          "not in the jobs file" in (refused(lambda: gb.read_ids(f, jobs_ab)) or ""))
src_box = open(os.path.join(HERE, "grpo_box.py"), encoding="utf-8").read()
check("training draws only from the jobs not held out",
      'pool = [i for i, j in enumerate(jobs) if j["id"] not in set(a.holdout_ids)]' in src_box
      and "rollouts([pool[i] for i in draws(len(pool), step, a.prompts, a.seed)], a.rollout)" in src_box)

import grpo_run  # noqa: E402
import grpo_capture  # noqa: E402
import train_box  # noqa: E402
pb = grpo_run.pinned_boot(train_box.BOOT)
check("GRPO boxes boot the library versions the parity runs measured (transformers, peft, fla, triton pinned)",
      all(x in pb for x in ("'transformers==5.26.0'", "'peft==0.22.0'", "'flash-linear-attention==0.6.1'",
                            "'triton==3.9.0'")) and "'transformers>=4.57'" not in pb)
check("grpo_run's box boots the pinned BOOT, never the bare one",
      'box.run_long("boot", pinned_boot(BOOT)' in open(os.path.join(HERE, "grpo_run.py"), encoding="utf-8").read()
      and 'box.run_long("boot", BOOT' not in open(os.path.join(HERE, "grpo_run.py"), encoding="utf-8").read())
prov = grpo_run.code_provenance({rel: grpo_run.sha(os.path.join(RECIPE, rel)) for rel in grpo_run.CODE})
check("code provenance names git HEAD, every uploaded file's sha256 and which of them are uncommitted",
      len(prov["head"]) >= 7 and set(prov["files"]) == set(grpo_run.CODE) and isinstance(prov["dirty"], list)
      and prov == grpo_run.code_provenance(prov["files"]), prov["head"])
check("the box logs that provenance at upload", "code_provenance(shas)" in open(os.path.join(HERE, "grpo_run.py"),
                                                                              encoding="utf-8").read())
check("pinned_boot refuses a BOOT it cannot pin", "update grpo_run.PINS" in (refused(lambda: grpo_run.pinned_boot("x")) or ""))
check("grpo_run.build_jobs refuses chat_plain", bool(refused(lambda: grpo_run.build_jobs([], families=("chat_plain",)))))
base = {k: v for k, v in zip(grpo_run.TRAIN_SETTINGS, ["Qwen/Qwen3.5-4B", 8, 8, 2e-5, 0.04, 16, 512, 7,
                                                        "chat_tools,injection", 2, "batched", None])}
check("TRAIN_SETTINGS and the test's values line up", len(base) == len(grpo_run.TRAIN_SETTINGS) == 12, base)
old = dict(base, init_adapter_sha="a" * 64, steps=6, cap=13)
now = types.SimpleNamespace(**dict(base, init_adapter_sha="a" * 64, steps=200, cap=90))
check("run_conflict: a relaunch with more steps and a bigger cap resumes", grpo_run.run_conflict(old, now) is None)
check("run_conflict: no manifest is no conflict", grpo_run.run_conflict(None, now) is None)
check("run_conflict: another start adapter is refused (a checkpoint never resumes onto another merge)",
      "start adapter" in (grpo_run.run_conflict(old, types.SimpleNamespace(**dict(vars(now), init_adapter_sha="b" * 64)))
                          or ""))
check("run_conflict: another lr, group or family set is refused",
      all(grpo_run.run_conflict(old, types.SimpleNamespace(**dict(vars(now), **{k: v}))) for k, v in
          (("lr", 1e-4), ("group", 4), ("families", "injection"), ("rollout", "serial"),
           ("holdout_sha", "c" * 64))))
with tempfile.TemporaryDirectory() as d:
    mp, np_ = os.path.join(d, "m.jsonl"), os.path.join(d, "n.jsonl")
    open(mp, "w").write("".join(json.dumps({"step": k, "box": 1}) + "\n" for k in (1, 2, 3)))
    open(np_, "w").write("".join(json.dumps({"step": k, "box": 2}) + "\n" for k in (3, 4)))
    grpo_run.merge_metrics(mp, np_)
    got = [(r["step"], r["box"]) for r in map(json.loads, open(mp))]
    check("metrics merge by step: an evicted box's steps stay, the resumed box's later copy of a step wins",
          got == [(1, 1), (2, 1), (3, 2), (4, 2)], got)
    ep, en = os.path.join(d, "e.jsonl"), os.path.join(d, "f.jsonl")
    open(ep, "w").write(json.dumps({"phase": "before", "mode": "batched", "id": "a", "box": 1}) + "\n")
    open(en, "w").write(json.dumps({"phase": "after", "mode": "batched", "id": "a", "box": 2}) + "\n")
    grpo_run.merge_metrics(ep, en, key=lambda r: (r["phase"], r["mode"], r["id"]))
    got = sorted((r["phase"], r["box"]) for r in map(json.loads, open(ep)))
    check("eval merge keeps the first box's before rows beside the resumed box's after rows",
          got == [("after", 2), ("before", 1)], got)

    class FakeBox:
        def get(self, remote, local):
            open(local, "w").write(json.dumps({"phase": "after", "mode": "batched", "id": "b", "box": 3}) + "\n")
    grpo_run.log = lambda *x, **k: None
    grpo_run.pull(FakeBox(), d, ["out/eval.jsonl"], {"out/eval.jsonl": "e.jsonl"})
    got = sorted((r["phase"], r["id"]) for r in map(json.loads, open(ep)))
    check("pull merges a box's eval.jsonl into the run's by key, never replacing it",
          got == [("after", "a"), ("after", "b"), ("before", "a")], got)
    jp, hp, ip = os.path.join(d, "jobs.jsonl"), os.path.join(d, "hold.txt"), os.path.join(d, "ev.txt")
    open(jp, "w").write("".join(json.dumps({"id": x}) + "\n" for x in ("a", "b", "c")))
    open(hp, "w").write("a\nb\n")
    open(ip, "w").write("a\n")
    ns = lambda **k: types.SimpleNamespace(**dict(dict(holdout=hp, eval_ids=ip, eval_after="batched", steps=30), **k))
    check("ids_conflict: held-out eval of held-out jobs is fine", grpo_run.ids_conflict(jp, ns()) is None)
    open(ip, "w").write("a\nc\n")
    check("ids_conflict: evaluating after training on a job the run trained on is refused",
          "needs every --eval-ids job in --holdout" in (grpo_run.ids_conflict(jp, ns()) or ""))
    check("ids_conflict: a parity box (no training) may evaluate any job", grpo_run.ids_conflict(jp, ns(steps=0)) is None)
    open(ip, "w").write("a\nzz\n")
    check("ids_conflict: an id not in the jobs file is refused at $0",
          "not in" in (grpo_run.ids_conflict(jp, ns(steps=0)) or ""))
sys.argv = ["grpo_run.py", "--run", "/nonexistent", "--init-adapter", "x", "--steps", "6", "--cap", "1",
            "--save-every", "0", "--max-boxes", "3"]
check("--save-every 0 with more than one box is refused before anything runs", "save-every 0" in (refused(grpo_run.main) or ""))
for fam in ("", "chat_plain", "injection,chat_honesty"):
    sys.argv = ["grpo_run.py", "--run", "/nonexistent", "--init-adapter", "x", "--steps", "6", "--cap", "1",
                "--families", fam]
    check(f"--families {fam!r} is refused before anything runs", "--families" in (refused(grpo_run.main) or ""))
with tempfile.TemporaryDirectory() as d:
    tar = os.path.join(d, "adapter.tar")
    open(tar, "wb").write(b"x")
    open(os.path.join(d, "jobs.jsonl"), "w").write(json.dumps({"family": "chat_tools"}) + "\n")
    sys.argv = ["grpo_run.py", "--run", d, "--init-adapter", tar, "--steps", "6", "--cap", "1", "--families", "injection"]
    why = refused(grpo_run.main)
    check("a jobs file whose jobs carry no Ollama token count is refused before any box",
          "carry no Ollama prompt token count" in (why or ""), why)
    open(os.path.join(d, "jobs.jsonl"), "w").write(json.dumps({"family": "chat_tools", "prompt_tokens": 5}) + "\n")
    why = refused(grpo_run.main)
    check("a jobs file left by an early stop with other families is refused, manifest or not",
          "holds ['chat_tools'] jobs" in (why or ""), why)
check("grpo_capture refuses a --plan naming chat_honesty", bool(refused(lambda: grpo_capture.parse_plan("chat_honesty=5"))))
check("grpo_capture refuses an empty --plan", bool(refused(lambda: grpo_capture.parse_plan(""))))
if os.environ.get("GRUX_SRC_V3"):
    import train_local as tl0
    case0 = next(c for c in tl0.sent(tl0.cases()) if c["family"] == "injection")

    class FakeClient:
        def __init__(self):
            self.paths = []

        def post(self, path, body, timeout=0):
            self.paths.append((path, bool(body.get("_debug_render_only"))))
            return {"message": {"role": "assistant", "content": "ok"}}
    fc = FakeClient()
    rows = grpo_capture.capture_job(fc, case0, 2, time.time() + 60, chat_only=True)
    check("capture --chat-only sends only /api/chat samples (no render, no raw generate), one per pass, seeds 7 and 8",
          fc.paths == [("/api/chat", False)] * 2 and [r["seed"] for r in rows] == [7, 8], fc.paths)
    src_cap = open(os.path.join(HERE, "grpo_capture.py"), encoding="utf-8").read()
    check("capture --quantize none imports with no --quantize flag (the merge's bf16 weights)",
          'flag = "" if q == "none" else f" --quantize {q}"' in src_cap)
check("grpo_capture reads injection=140,chat_tools=60",
      grpo_capture.parse_plan("injection=140, chat_tools=60") == {"injection": 140, "chat_tools": 60})
check("the box gets the scorer modules and the trainer, nothing else of the recipe",
      sorted(os.path.basename(x) for x in grpo_run.CODE) == sorted(
          ["grpo_box.py", "qwen35_parse.py", "suite.py", "local_turn.py", "rules.py", "holdout.py", "holdout_v2.py",
           "holdout_local.py"]) and all(os.path.exists(os.path.join(RECIPE, x)) for x in grpo_run.CODE))

if os.environ.get("GRUX_SRC_V3"):
    import train_run as tr
    with tempfile.TemporaryDirectory() as d:
        init = os.path.join(d, "init.tar")
        open(init, "wb").write(b"rft")
        check("train_run --init-adapter needs <run>/adapter.tar (it never trains a stacked adapter)",
              "needs" in (tr.init_adapter_conflict(d, init) or ""))
        open(os.path.join(d, "adapter.tar"), "wb").write(b"grpo")
        check("train_run --init-adapter with an adapter out and no manifest is fine", tr.init_adapter_conflict(d, init) is None)
        check("train_run --init-adapter refuses a missing file",
              "does not exist" in (tr.init_adapter_conflict(d, init + ".nope") or ""))
        json.dump({"init_adapter_sha": tr.file_sha(init)}, open(os.path.join(d, "manifest.json"), "w"))
        check("train_run --init-adapter: the same start adapter again resumes", tr.init_adapter_conflict(d, init) is None)
        other = os.path.join(d, "other.tar")
        open(other, "wb").write(b"r5")
        check("train_run --init-adapter: another start adapter in the same run dir is refused",
              "was merged with start adapter" in (tr.init_adapter_conflict(d, other) or ""))
        check("train_run without --init-adapter into a run dir merged stacked is refused (one dir, one model)",
              "was merged with start adapter" in (tr.stack_conflict(d, None) or ""))
        json.dump({"seed": 7}, open(os.path.join(d, "manifest.json"), "w"))
        check("train_run --init-adapter into a plain run dir (no start adapter on record) is refused",
              "was merged with start adapter" in (tr.init_adapter_conflict(d, init) or ""))
        check("a plain run dir relaunched plain is fine", tr.stack_conflict(d, None) is None)
    src = open(os.path.join(HERE, "box_train.py"), encoding="utf-8").read()
    check("box_train merges --init-adapter before the run's own adapter, and only on --merge-only",
          src.index("PeftModel.from_pretrained(model, a.init_adapter).merge_and_unload()")
          < src.index("return save_merged(PeftModel.from_pretrained(model, a.merge_only), tok, a)")
          and "--init-adapter is for --merge-only" in src)
if os.environ.get("GRUX_SRC_V3"):
    import train_local as tl
    cs = tl.sent(tl.cases())
    jobs = grpo_run.build_jobs(cs)
    want = [c for c in cs if c["family"] in ("chat_tools", "injection")]
    check(f"build_jobs: one job per sent chat_tools and injection case ({len(jobs)} of {len(want)})",
          [j["id"] for j in jobs] == [c["id"] for c in want])
    bad = [j["id"] for j in jobs if (lambda r: r["body"]["messages"] != j["messages"] or r["body"].get("tools", []) !=
                                     j["tools"] or r["offered"] != j["offered"])(tl.request_local(j["case"], grpo_run.SHOWN))]
    check("build_jobs: every job's messages, tools and offered list are train_local's for the shipped 4B", not bad, bad[:3])
    two = [j["case"] for j in jobs[:2]]
    counts = {two[0]["id"]: (dict(tl.request_local(two[0], grpo_run.SHOWN)["body"], model=None), 4321),
              two[1]["id"]: ({"messages": []}, 99)}
    j2 = grpo_run.build_jobs(two, counts=counts)
    check("build_jobs: Ollama's prompt token count rides only on a job whose reference request is the same bytes",
          j2[0].get("prompt_tokens") == 4321 and "prompt_tokens" not in j2[1], [j.get("prompt_tokens") for j in j2])
    with tempfile.TemporaryDirectory() as d:
        probe = os.path.join(d, "probe.json")
        json.dump([{"job": j, "reply": tl.ideal_reply(j["case"], {"offered": j["offered"]})} for j in jobs], open(probe, "w"))
        box = os.path.join(d, "box")
        os.makedirs(box)
        for rel in grpo_run.CODE:
            os.symlink(os.path.join(RECIPE, rel), os.path.join(box, os.path.basename(rel)))
        code = ("import json, sys; sys.path.insert(0, '.'); import holdout_local; d = json.load(open(sys.argv[1])); "
                "print(sum(holdout_local.score_local(x['job']['case'], x['reply'], {'offered': x['job']['offered'], "
                "'prefill': x['job']['prefill']})[0] for x in d))")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GRUX_SRC")}
        out = subprocess.run([sys.executable, "-I", "-c", code, probe], cwd=box, env=env, capture_output=True, text=True)
        check(f"score_local in a box-shaped directory with no Grux source passes every ideal reply "
              f"({out.stdout.strip()} of {len(jobs)})", out.returncode == 0 and out.stdout.strip() == str(len(jobs)),
              out.stderr[-300:])
else:
    print("SKIP  build_jobs and the box-shaped scorer check need GRUX_SRC_V3")

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    proc = gb.ollama_sampler(torch, 1.5, 2, 0.5, 0.95)
    logits = torch.tensor([[2.0, 1.9, 0.0, -1.0]])
    got = proc(torch.tensor([[0]]), logits).exp()[0]
    # token 0 was seen: 2.0 - 1.5 = 0.5, so the top 2 are 1 (1.9) and 0 (0.5); softmax at 0.5 then top_p 0.95
    import math
    p1, p0 = math.exp(1.9 / 0.5), math.exp(0.5 / 0.5)
    want1 = p1 / (p1 + p0)
    check("sampler: penalty, then top_k, then temperature, then top_p (Ollama's order)",
          abs(got[1].item() - (1.0 if want1 >= 0.95 else want1)) < 1e-5 and got[2].item() == 0 and got[3].item() == 0,
          got.tolist())
    sys.modules.setdefault("transformers", types.SimpleNamespace(GenerationConfig=lambda **k: k,
                                                                 LogitsProcessorList=list))
    END, PAD = 90, 91

    class FakeGen:
        """generate(): appends, per row, the row's first real token + 1, then END. Records what it was given; raises
        OOM above `oom_above` rows."""
        device = "cpu"

        def __init__(self, oom_above=10 ** 9):
            self.calls, self.oom_above = [], oom_above

        def generate(self, input_ids, attention_mask, generation_config, logits_processor):
            if input_ids.shape[0] > self.oom_above:
                raise torch.cuda.OutOfMemoryError("fake")
            self.calls.append((input_ids.clone(), attention_mask.clone()))
            first = torch.stack([row[m.bool()][0] for row, m in zip(input_ids, attention_mask)])
            tail = torch.stack([first + 1, torch.full_like(first, END)], 1)
            return torch.cat([input_ids, tail], 1)
    a5 = types.SimpleNamespace(group=3, max_new=4, presence_penalty=1.5, top_k=20, temperature=0.5, top_p=0.95,
                               gen_batch=6)
    fg = FakeGen()
    got = gb.sample_batch(torch, fg, [[1, 2, 3], [5]], a5, [END], PAD)
    ids, mask = fg.calls[0]
    check("batched rollouts: one generate call, every prompt x group, left padded with a mask over the real tokens",
          len(fg.calls) == 1 and tuple(ids.shape) == (6, 3) and ids[3].tolist() == [PAD, PAD, 5]
          and mask[3].tolist() == [0, 0, 1] and mask[0].tolist() == [1, 1, 1], (ids.tolist(), mask.tolist()))
    check("batched rollouts: completions come back per prompt, cut after the end token",
          got == [[[2, END]] * 3, [[6, END]] * 3], got)
    fg = FakeGen(oom_above=3)
    got = gb.sample_many(torch, fg, [[1], [2], [3], [4]], a5, [END], PAD)
    check("an out-of-memory generate call halves the chunk and retries; nothing is lost or reordered",
          [c[0] for c in got] == [[2, END], [3, END], [4, END], [5, END]] and all(c[0].shape[0] <= 3 for c in fg.calls),
          [tuple(x[0].shape) for x in fg.calls])
    fg2 = FakeGen(oom_above=3)
    gb.sample_many(torch, fg2, [[1], [2]], a5, [END], PAD)
    check("the smaller size after an OOM is kept for later calls (no failed attempt every step)",
          getattr(a5, "_gen_per", None) == 1 and all(c[0].shape[0] <= 3 for c in fg2.calls))

    class FakeDecoder:
        """generate(): greedy over 64 tokens. Next-token logits: 4 on (last real token + 1) % 64, 3 on +2, -6 elsewhere.
        A left-padded row gets `tail` added to tokens 30 and up (rounding-sized, outside the sampler's support) and
        `shift` added to token 5 (a broken mask)."""
        device = "cpu"

        def __init__(self, tail=0.0, shift=0.0, second=3.0, nudge=0.0):
            self.tail, self.shift, self.second, self.nudge = tail, shift, second, nudge

        def generate(self, input_ids, attention_mask, generation_config):
            seqs, scores = input_ids.clone(), []
            padded = (attention_mask == 0).any(-1)
            for _ in range(generation_config["max_new_tokens"]):
                last = seqs[:, -1]
                lg = torch.full((seqs.shape[0], 64), -6.0)
                lg[torch.arange(seqs.shape[0]), (last + 1) % 64] = 4.0
                lg[torch.arange(seqs.shape[0]), (last + 2) % 64] = self.second
                lg[padded, (last[padded] + 2) % 64] += self.nudge
                lg[padded, 30:] += self.tail
                lg[padded, 5] += self.shift
                scores.append(lg)
                seqs = torch.cat([seqs, lg.argmax(-1, keepdim=True)], 1)
            return types.SimpleNamespace(sequences=seqs, scores=scores)
    check("left-padding check passes when padding changes nothing (16 decode steps compared)",
          gb.check_left_padding(torch, FakeDecoder(), [3, 4], [1, 2, 3, 4, 5], PAD, a5) == (0.0, 16))
    tv, n = gb.check_left_padding(torch, FakeDecoder(tail=0.2), [3, 4], [1, 2, 3, 4, 5], PAD, a5)
    check("left-padding check tolerates rounding-sized moves of the far tail at every decode step",
          tv <= 0.10 and n == 16, (tv, n))
    why = refused(lambda: gb.check_left_padding(torch, FakeDecoder(shift=20.0), [3, 4], [1, 2, 3, 4, 5], PAD, a5))
    check("left-padding check refuses when padding changes a clear greedy choice (a broken mask)",
          "left padding moves rollouts" in (why or ""), why)
    tvr, _ = gb.check_left_padding(torch, FakeDecoder(shift=20.0), [3, 4], [1, 2, 3, 4, 5], PAD, a5, tol=1.0)
    check("left-padding check at tol 1 only reports (a parity run measures rewards instead)", tvr > 0.5, tvr)
    why = refused(lambda: gb.check_left_padding(torch, FakeDecoder(shift=6.5), [3, 4], [1, 2, 3, 4, 5], PAD, a5))
    check("left-padding check refuses a drift over the tolerance at any decode step", "max TV" in (why or ""), why)
    tv, n = gb.check_left_padding(torch, FakeDecoder(second=3.95, nudge=0.06), [3, 4], [1, 2, 3, 4, 5], PAD, a5)
    check("a near tie (lead under 0.5 nats) that rounding flips does not refuse a good box", tv <= 0.10 and n == 1,
          (tv, n))
else:
    print("SKIP  the sampler check needs torch")

print("SELF-TEST", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
