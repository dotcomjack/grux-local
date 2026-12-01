#!/usr/bin/env python3
"""Held-out local scored on the box (2026-12-01): the Mac app's own chat turn, at each tier's Mac window, sent to a
box's Ollama by train_run.score_model, so no model file has to come to this machine to be judged. No box, no model:
a stub client answers.

  1. each tier's request is eval_local's (--set local) for the shipped tag at that tier's window, byte for byte, but
     the model field: ABOUT_YOU says "Grux Local" whatever the box calls the model;
  2. a message Grux 3.3.1 answers itself is written as status not_sent (eval_local's row), never posted, outside the
     pass rate, and never resent by a rerun;
  3. the scorer is given the request (the tools that turn offered, its prefill), and the row carries eval_local's
     local fields, so compare_local.py reads a box file as it reads a Mac file;
  4. train_run scores local for a Grux tier (before held-out v4), not for a model that is no tier, and its preflight
     names local when the 3.3.1 source tree is missing;
  5. train_run pulls no pack unless --pull; the autopilot (whose Mini gate untars the pack) asks for it;
  6. gguf_run scores local on every GGUF tier and on the shipped tags, counts a not_sent row in no rate, rescores a
     shipped tag scored before local, refuses to exit 0 for a tier "scored" without local rows, and writes a tier's
     final "scored" only after its pull.
Prints PASS or FAIL per check; exit 1 on any FAIL.

  GRUX_SRC=<Grux v3.1.0 Sources/Grux> GRUX_SRC_V3=<Grux v3.3.1 Sources/Grux> python3 recipe/s2/test_box_local.py
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
try:
    import daytona  # noqa: F401
except ImportError:   # the box SDK is not needed to score through a stub client
    sys.modules["daytona"] = types.SimpleNamespace(**{n: object for n in (
        "CreateSandboxFromImageParams", "Daytona", "GpuType", "Image", "ListSandboxesQuery", "Resources",
        "SessionExecuteRequest")})
import holdout_local  # noqa: E402
import local_turn  # noqa: E402
import train_run as t  # noqa: E402
import gguf_run as g  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def rows(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


CASES = holdout_local.cases()
BOX_TAG = "gguf-grux-qwen35-9b"   # a dashed box name: the display-name trap of 2026-11-28

# --------------------------------------------------------------------------- 1. the same bytes as eval_local
WANT = {"2b": 8_192, "4b": 16_384, "9b": 32_768, "pro": 32_768}
for tier, window in WANT.items():
    _, request, _ = t.local_set(tier)
    shipped = f"gruxai.com/grux/grux-local:{tier}"
    same, sent, windows, shown = True, 0, set(), True
    for c in CASES:
        mine = request(c, BOX_TAG)
        mac = holdout_local.request_local(c, shipped, holdout_local.memory_for(window))   # what eval_local sends
        if "not_sent" in mac:
            same = same and mine == mac
            continue
        sent += 1
        windows.add(mine["body"]["options"]["num_ctx"])
        back = dict(mine["body"], model=shipped)
        same = same and json.dumps(back) == json.dumps(mac["body"]) and mine["body"]["model"] == BOX_TAG \
            and {k: v for k, v in mine.items() if k != "body"} == {k: v for k, v in mac.items() if k != "body"}
        system = json.dumps(mine["body"]["messages"])
        shown = shown and "Grux Local" in system and local_turn.display_name(BOX_TAG) not in system
    check(f"{tier}: every request is eval_local's for the shipped tag at {window}, but the model field", same and sent > 200,
          f"sent {sent}")
    check(f"{tier}: num_ctx is the tier's Mac window", windows == {window}, str(windows))
    check(f"{tier}: ABOUT_YOU names Grux Local, never the box's name", shown)

# --------------------------------------------------------------------------- 2, 3. score_model on the local set


class Stub:
    """Answers every chat with one plain line; records what was posted."""
    def __init__(self):
        self.posts = []

    def post(self, path, body, timeout=None):
        self.posts.append(body)
        return {"message": {"role": "assistant", "content": "Done."}, "prompt_eval_count": 1234, "eval_count": 7}

    def get(self, path, timeout=None):
        return {}


t.time.sleep = lambda s: None
seen_req = []
real_score = holdout_local.score_local


def spy(c, raw, req):
    seen_req.append(req)
    return real_score(c, raw, req)


holdout_local.score_local = spy
run = tempfile.mkdtemp()
stub = Stub()
try:
    t.score_model(stub, BOX_TAG, run, 4, 1, sets={"local": t.local_set("4b")})
    raised = ""
except Exception as e:   # a request or scorer the loop cannot use stops the set (SetDamaged)
    raised = f"{type(e).__name__}: {str(e)[:200]}"
holdout_local.score_local = real_score
check("score_model scores the local set on a box that answers (not_sent rows and the scorer's request handled)",
      not raised, raised)
p = t.eval_path(run, BOX_TAG, "local", 1)
r = rows(p)
not_sent = [x for x in r if x.get("status") == "not_sent"]
scored = [x for x in r if x.get("status") == "scored"]
mac_not_sent = sum("not_sent" in holdout_local.request_local(c, "gruxai.com/grux/grux-local:4b", 16) for c in CASES)
check("every local case has one row", sorted(x["case"] for x in r) == sorted(c["id"] for c in CASES), f"{len(r)} rows")
check("the messages 3.3.1 answers itself are not_sent rows, as on the Mac",
      len(not_sent) == mac_not_sent > 0 and all(x.get("why") and "pass" not in x for x in not_sent),
      f"{len(not_sent)} against {mac_not_sent}")
check("... and none of them was posted", len(stub.posts) == len(scored) == len(CASES) - mac_not_sent,
      f"{len(stub.posts)} posts, {len(scored)} scored")
check("the scorer was given each request (offered tools, prefill)",
      len(seen_req) == len(scored) and all("offered" in q and "prefill" in q for q in seen_req))
check("a scored row carries eval_local's local fields",
      all({"offered", "prompt_tokens", "out_tokens", "tool_list"} <= set(x) for x in scored)
      and all(x["tool_list"] == "stable" or x["tool_list"].startswith("ranked: ") for x in scored))
log = open(os.path.join(run, "run.log")).read()
check("the set's log line counts the sent cases only, and names the not-sent ones",
      f"/{len(scored)} pass, {len(not_sent)} not sent" in log, log[-300:])
again = Stub()
t.score_model(again, BOX_TAG, run, 4, 1, sets={"local": t.local_set("4b")})
check("a rerun sends nothing: scored and not_sent cases are both done", again.posts == [] and len(rows(p)) == len(r))
cmp = os.path.expanduser("~/Code/AI/grux-local/results/laptop-eval-20261128/compare_local.py")
if os.path.exists(cmp):
    out = subprocess.run([sys.executable, cmp, p, p], capture_output=True, text=True)
    check("compare_local.py reads a box file as a Mac file", out.returncode == 0 and f"not sent {len(not_sent)}" in out.stdout,
          out.stdout[:200] + out.stderr[-200:])

summ = subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "summarize.py"), p], capture_output=True, text=True)
check("summarize.py reads a local file: not_sent rows in no count, named apart",
      summ.returncode == 0 and f"pass 0/{len(scored)} " in summ.stdout and f"not sent {len(not_sent)}" in summ.stdout,
      summ.stdout[:200] + summ.stderr[-200:])


class Down:
    """A box that answers /api/tags (it is up) but fails every chat: the model is broken, not the box."""
    def __init__(self):
        self.posts = 0

    def post(self, path, body, timeout=None):
        self.posts += 1
        raise RuntimeError("500 model runner crashed")

    def get(self, path, timeout=None):
        return {}


down = Down()
try:
    t.score_model(down, BOX_TAG, tempfile.mkdtemp(), 1, 1, sets={"local": t.local_set("4b")})
    damaged = ""
except t.SetDamaged as e:
    damaged = str(e)
# the set's own count, not the stub's posts: the pool runs ahead of the loop that reads its results
check("a model failing every local request stops at its first sent jobs (not_sent rows do not dilute the early check)",
      f": {t.EARLY_ERRORS} of {t.EARLY_ERRORS} jobs errored twice" in damaged, damaged or "no SetDamaged")
built = []
real_req = holdout_local.request_local


def spy_req(c, model, gb=16):
    r_ = real_req(c, model, gb)
    built.append((c["family"], "not_sent" not in r_))
    return r_


holdout_local.request_local = spy_req
t.preflight_sets(["local"])
holdout_local.request_local = real_req
fams = {c["family"] for c in CASES}
check("local's preflight builds a sent turn for every family (a not_sent case never builds one)",
      {f for f, sent_ in built if sent_} == fams, str(sorted({f for f, sent_ in built if sent_})))

t.SETS["fake"] = (lambda: [{"id": "x1", "family": "f"}, {"id": "x2", "family": "f"}], lambda c, m: {"not_sent": "pim"}, None)
pre_fake = t.preflight_sets(["fake"])
del t.SETS["fake"]
check("preflight names a family none of whose cases is sent (its turn is never built here)",
      pre_fake == ["fake: family f has no case a model is sent"], str(pre_fake))

# --------------------------------------------------------------------------- 4. train_run: which sets, preflight
order = list(t.sets_for("9b"))
check("a Grux tier scores local, before held-out v4 (a cap cuts v4 first)",
      "local" in order and order.index("local") == order.index("holdout_v4") - 1, str(order))
check("a model that is no Grux tier scores no local (its window is no Mac's)", "local" not in t.sets_for(None))
check("every Grux base maps to its tier", {t.HF_TIER[m] for m in t.HF_TIER} == set(WANT)
      and all(t.HF_TIER.get(g.TIERS[k][0]) == k for k in g.TIERS))
saved_env = os.environ.get("GRUX_SRC_V3")
os.environ["GRUX_SRC_V3"] = tempfile.mkdtemp()
pre = subprocess.run([sys.executable, "-c", "import sys, types; sys.path[:0] = [%r, %r]\n"
                      "try:\n    import daytona\nexcept ImportError:\n"
                      "    sys.modules['daytona'] = types.SimpleNamespace(**{n: object for n in ('CreateSandboxFromImageParams', "
                      "'Daytona', 'GpuType', 'Image', 'ListSandboxesQuery', 'Resources', 'SessionExecuteRequest')})\n"
                      "import train_run; print([x for x in train_run.preflight_sets(['local'])])" % (HERE, os.path.dirname(HERE))],
                     capture_output=True, text=True, env=dict(os.environ))
os.environ["GRUX_SRC_V3"] = saved_env or ""
check("preflight names local when the 3.3.1 source tree is missing, once", pre.stdout.count("local: ") == 1,
      pre.stdout + pre.stderr[-300:])

# --------------------------------------------------------------------------- 5. no pack unless asked


def manifest_pull(*flags):
    """train_run's main as a fresh process with --until train and no meter: it writes manifest.json, then stops
    before any box. Returns the manifest's pull."""
    d = tempfile.mkdtemp()
    data = os.path.join(d, "train.jsonl")
    open(data, "w").write("{}\n")
    boot = ("import runpy, sys, types\n"
            "try:\n    import daytona\nexcept ImportError:\n"
            "    sys.modules['daytona'] = types.SimpleNamespace(**{n: object for n in ('CreateSandboxFromImageParams', "
            "'Daytona', 'GpuType', 'Image', 'ListSandboxesQuery', 'Resources', 'SessionExecuteRequest')})\n"
            f"sys.argv = {[os.path.join(HERE, 'train_run.py')]!r} + sys.argv[1:]\n"
            f"runpy.run_path({os.path.join(HERE, 'train_run.py')!r}, run_name='__main__')\n")
    subprocess.run([sys.executable, "-I", "-c", boot, "--run", os.path.join(d, "run"), "--model", "Qwen/Qwen3.5-4B",
                    "--data", data, "--until", "train", *flags], capture_output=True, text=True, timeout=300)
    m = os.path.join(d, "run", "manifest.json")
    return json.load(open(m)).get("pull") if os.path.exists(m) else "no manifest"


check("train_run pulls no pack by default; --pull asks for it; --no-pull still parses",
      (manifest_pull(), manifest_pull("--pull"), manifest_pull("--no-pull")) == (False, True, False),
      str((manifest_pull(), manifest_pull("--pull"), manifest_pull("--no-pull"))))
src = open(os.path.join(HERE, "train_run.py")).read()
check("the pack pull runs only under a.pull", "if a.pull:   # only the trained model" in src)
auto = open(os.path.join(os.path.dirname(HERE), "autopilot", "train.py")).read()
check("the autopilot asks for the pack its Mini gate untars", '"--pull",' in auto)

# --------------------------------------------------------------------------- 6. gguf_run
check("a GGUF tier is scored on local, compared with its MLX build on the four older sets only",
      g.GGUF_SETS == g.COMPARED_SETS + ("local",) and "local" not in g.COMPARED_SETS)
check("the shipped tags are scored on local by default", "local" in g.SHIPPED_SETS
      and g.parse_args(["--run", run, "--train-root", run]).shipped_sets == list(g.SHIPPED_SETS))
check("a not_sent row is in no rate", g.tally([{"status": "scored", "pass": True}, {"status": "scored", "pass": False},
                                                {"status": "not_sent", "why": "x"}]) == [1, 2])
check("a shipped tag scored before local is scored again for local",
      not g.shipped_done({"stage": "scored"}, list(g.SHIPPED_SETS))
      and g.shipped_done({"stage": "scored"}, ["holdout", "holdout_v2", "s1"])
      and g.shipped_done({"stage": "scored", "sets": list(g.SHIPPED_SETS)}, list(g.SHIPPED_SETS)))
root, sr = tempfile.mkdtemp(), tempfile.mkdtemp()
os.makedirs(os.path.join(root, "9b"))
json.dump({"tag": "grux-qwen35-9b"}, open(os.path.join(root, "9b", "manifest.json"), "w"))
GA = argparse.Namespace(train_root=root, shipped_run=sr, shipped_sets=list(g.SHIPPED_SETS))
gaps = g.local_gaps(GA, {"9b": {"stage": "scored"}}, {"shipped-9b": {"stage": "scored"}})
check("a tier and a shipped tag scored without local rows keep the run from exiting 0",
      len(gaps) == 2 and gaps[0].startswith("9b: scored with 0 of") and gaps[1].startswith("shipped-9b: scored with 0"),
      str(gaps))
model = g.gguf_model("grux-qwen35-9b")
with open(t.eval_path(os.path.join(root, "9b"), model, "local", 1), "w") as f:
    for c in CASES:
        f.write(json.dumps({"case": c["id"], "status": "scored", "pass": True}) + "\n")
with open(t.eval_path(sr, "shipped-9b", "local", 1), "w") as f:
    for c in CASES:
        f.write(json.dumps({"case": c["id"], "status": "scored", "pass": True}) + "\n")
check("... and full local rows clear them", g.local_gaps(GA, {"9b": {"stage": "scored"}}, {"shipped-9b": {"stage": "scored"}}) == [])
check("a killed tier needs no local rows", g.local_gaps(GA, {"2b": {"stage": "killed"}}, {}) == [])
gsrc = open(os.path.join(HERE, "gguf_run.py")).read()
body = gsrc[gsrc.index("def run_tier("):gsrc.index("def run_shipped(")]
check("evaluate is given the tier (local needs its window)", "evaluate(client, model, tier_dir, mlx_tag, a, tier)" in body)
# the order of "scored" and the pull is proven by behavior in test_gguf_run.py (a fetch that reads the status)

print("SELF-TEST", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
sys.exit(1 if FAILS else 0)
