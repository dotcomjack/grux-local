#!/usr/bin/env python3
"""S2 train and score run (see recipe/README.md; caps: training $40 per model, eval $10).

One leased spot box at a time: train a LoRA (every checkpoint pulled out the moment it lands), merge,
import the base and the trained model into the box's Ollama as nvfp4 (the format a Mac serves; --quantize adds
or swaps types, each scored as its own model),
score both on the S1 suite, the frozen held-out sets v1, v2, v3 and v4, and held-out local (the chat turns as the Mac app
sends them, at the tier's own Mac window) --passes times with thinking off. The trained model's Ollama pack comes here
only with --pull, when the disk here allows (pull.json says what happened; the base is public and never pulled): held-out
local is scored on the box, so a pack is needed only for a Mac's own first-token and memory numbers (2026-12-01: two
of three tier packs pulled overnight were never read, and they crowded out the files that were). A spot box goes
without warning (measured 2026-10-22), so a new box
resumes from the last checkpoint pulled out, skips training once the adapter is out, and skips every
case already scored. Nothing of ours but the training file goes in; nothing leaves but files.

  DAYTONA_API_KEY=<your key> .venv/bin/python s2/train_run.py \\
    --run s2/results/train-4b-<stamp> --model Qwen/Qwen3.5-4B --data s2/results/data-<stamp>/train.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import holdout  # noqa: E402
import holdout_v2  # noqa: E402
import holdout_v3  # noqa: E402
import holdout_v4  # noqa: E402
import holdout_local  # noqa: E402
import suite  # noqa: E402
from eval_run import BOX_EXTRA, EARLY_ERRORS, PRICE, log, skip_max  # noqa: E402
from train_box import BOOT, TrainBox  # noqa: E402
import lease  # noqa: E402

suite.THINK = False   # Grux sends think false on every Ollama call (loop row D-THINK, PROVEN)
MODELFILE = ("FROM {src}\nRENDERER qwen3.5\nPARSER qwen3.5\nPARAMETER temperature 1\nPARAMETER top_k 20\n"
             "PARAMETER top_p 0.95\nPARAMETER presence_penalty 1.5\nPARAMETER min_p 0\n")
SETS = {"holdout_v3": (holdout_v3.cases, None, None),   # first: the gate's set; a job runs step by step (run_case)
        "holdout": (holdout.cases, holdout.request_holdout, holdout.score_holdout),
        "holdout_v2": (holdout_v2.cases, holdout_v2.request_v2, holdout_v2.score_v2),
        "s1": (suite.cases, suite.request, suite.score),
        "holdout_v4": (holdout_v4.cases, None, None)}   # last: held-out v3's runner and scorer; a cap cuts it first
# Held-out local (eval_local.py --set local) on the box: each tier at the window Grux 3.3.1 gives its Mac
# (LocalTurn.contextTokens: 8 GB 8,192, 16 GB 16,384, 24 GB and up 32,768). The 2B is the 8 GB tier, the 4B the 16 GB
# one, the 9B and the Pro 24 GB and up. Every request names the shipped tag of its tier in ABOUT_YOU, so a candidate
# and the shipped build send the same bytes but the model field: a dashed box tag printed "Gguf Grux Qwen35 9b" into
# every request where a Mac prints "Grux Local" (2026-11-28: 0 to 2 cases moved by the name alone).
LOCAL_WINDOW = {"2b": 8_192, "4b": 16_384, "9b": 32_768, "pro": 32_768}
# Ollama 0.40.8's `create --quantize` types for a safetensors source (cmd/create_safetensors.go), plus "none": the
# merge's own bf16 weights, imported with no --quantize. nvfp4 is what a Mac serves and keeps every reader's names.
QUANTIZE = ("nvfp4", "none", "int4", "int8", "mxfp4", "mxfp8")
SHIPPED_NAME = "gruxai.com/grux/grux-local:{}"
HF_TIER = {"Qwen/Qwen3.5-2B": "2b", "Qwen/Qwen3.5-4B": "4b", "Qwen/Qwen3.5-9B": "9b", "Qwen/Qwen3.5-35B-A3B": "pro"}


def local_set(tier):
    """(cases, request, score) for held-out local at `tier`'s Mac window. A request is eval_local's for the shipped
    tag, sent to `model`; a message 3.3.1 answers with no model comes back as {"not_sent": why}. The scorer takes the
    request too (the tools that turn offered, its prefilled reply start), so it is marked takes_request."""
    window = LOCAL_WINDOW[tier]
    memory_gb, shown = holdout_local.memory_for(window), SHIPPED_NAME.format(tier)

    def request(case, model):
        req = holdout_local.request_local(case, shown, memory_gb)
        if "body" in req:   # same key order: only the model's value changes
            req = dict(req, body=dict(req["body"], model=model))
        return req

    def score(case, raw, req):
        return holdout_local.score_local(case, raw, req)
    score.takes_request = True
    return holdout_local.cases, request, score


def sets_for(tier=None):
    """SETS in order, with held-out local before held-out v4 (a cap cuts v4 first) when `tier` is a Grux tier."""
    out = {}
    for name, fns in SETS.items():
        if name == "holdout_v4" and tier in LOCAL_WINDOW:
            out["local"] = local_set(tier)
        out[name] = fns
    if tier in LOCAL_WINDOW and "local" not in out:
        out["local"] = local_set(tier)
    return out


def quant_name(name, quant):
    """The Ollama name of `name` imported as `quant`: nvfp4 keeps the plain name (the row files every reader and the
    old runs use), none is -bf16, any other type is -<type>."""
    return name if quant == "nvfp4" else name + ("-bf16" if quant == "none" else "-" + quant)


def parse_quantize(text):
    """(types in order, None) or (None, why not). Checked before any box: a type Ollama refuses would fail its import
    only after a box had booted, downloaded the base and merged."""
    quants = [q.strip() for q in text.split(",") if q.strip()]
    bad = [q for q in quants if q not in QUANTIZE]
    if not quants or bad:
        return None, f"--quantize {text!r}: each type must be one of {', '.join(QUANTIZE)}"
    if len(set(quants)) != len(quants):
        return None, f"--quantize {text!r} names a type twice"
    return quants, None


def parse_sets(text, tier):
    """(set names in scoring order, None) or (None, why not): "all" is every set for this tier (sets_for)."""
    allowed = list(sets_for(tier))
    if text.strip() == "all":
        return allowed, None
    names = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in names if s not in allowed]
    if not names or bad or len(set(names)) != len(names):
        return None, f"--sets {text!r}: name each set once, from {', '.join(allowed)} (or all)"
    return [s for s in allowed if s in names], None


def build_list(tag, base_tag, skip_base, quants):
    """[(Ollama name, source dir, quantize type)]: per type, the base (unless --skip-base), then the trained model."""
    out = []
    for q in quants:
        if not skip_base:
            out.append((quant_name(base_tag, q), "/workspace/base", q))
        out.append((quant_name(tag, q), "/workspace/out/merged", q))
    return out


def save_manifest(box, name, run_dir):
    """The imported model's Ollama manifest (every layer's digest) as <run>/manifest-<name>.json, so a build can be
    checked against a published one and a pack against what was scored. Never raises: the scores matter more."""
    try:
        link = f"/root/.ollama/models/manifests-v2/ollama.com/library/{name}/latest"
        code, real = box.sh(f"readlink -f {link}", timeout=60)
        if code != 0 or not real.strip():
            log(f"manifest of {name} not read: {real.strip()[-120:]}", run_dir)
            return False
        dest = os.path.join(run_dir, f"manifest-{name}.json")
        box.get(real.strip(), dest + ".part")
        json.load(open(dest + ".part"))   # a manifest that does not parse is not kept
        os.replace(dest + ".part", dest)
        return True
    except Exception as e:
        try:
            os.remove(os.path.join(run_dir, f"manifest-{name}.json.part"))
        except OSError:
            pass
        log(f"manifest of {name} not saved: {type(e).__name__}: {str(e)[:120]}", run_dir)
        return False


ALLOC = "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"   # less cached-but-free memory for kernels outside PyTorch


class BoxGone(RuntimeError):
    """The box's Ollama stopped answering mid-set: nothing more is written, the next box resumes the set."""


class SetDamaged(RuntimeError):
    """The box answers but the model fails job after job (eval_run's skip_max, or its first EARLY_ERRORS): the set
    stops, its skips are not written, and a rerun scores those jobs again."""


def preflight_sets(names=None):
    """Build every scoring set's cases and the first case's request on this machine, before any box exists.
    Returns the problems (empty when every set can be scored). Measured 2026-11-17: v1 needs Grux 3.1.0's source
    (GRUX_SRC) and the launcher had none, so a 2B scoring box ran 17 minutes of setup before v1's first request
    failed; this check fails in seconds for $0. `names` checks only those sets (gguf_run scores no held-out v4).
    Held-out local is built at each of its windows (a tier's tools depend on its window)."""
    bad = []
    checks = list(SETS.items())
    if names is None or "local" in names:
        checks += [("local", local_set(t)) for t in ("2b", "4b", "9b")]
    for name, (cases_fn, request, _score) in checks:
        if names is not None and name not in names:
            continue
        try:
            cases = cases_fn()
            if not cases:
                bad.append(f"{name}: no cases")
                continue
            first = {}
            for c in cases:   # one per family: each reads its own files
                first.setdefault(c["family"], []).append(c)
            for fam, group in first.items():
                for case in group:   # the first case that is sent: a not_sent one never builds the turn itself
                    if request is None:
                        holdout_v3.request_v3(case, "preflight")
                        break
                    if "not_sent" not in request(case, "preflight"):
                        break
                else:   # every case of the family is answered with no model: its turn was never built here
                    bad.append(f"{name}: family {fam} has no case a model is sent")
        except (Exception, SystemExit) as e:   # holdout_v3.wire_tools exits on a source tree that is not 3.3.1
            bad.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    return list(dict.fromkeys(bad))   # local at three windows fails three times alike: once is the news


def eval_path(run_dir, model, name, k):
    """Pass 1 keeps the name every reader already uses; pass k > 1 adds -pass<k>. A registry tag's `/` and `:` become
    `_`, as eval_run names its files (a local tag has neither, so its name is unchanged)."""
    model = model.replace(":", "_").replace("/", "_")
    return os.path.join(run_dir, f"eval-{model}-{name}" + (f"-pass{k}" if k > 1 else "") + ".jsonl")


def scored(path):
    if not os.path.exists(path):
        return set()
    out = set()
    for line in open(path):
        try:
            out.add(json.loads(line)["case"])
        except (ValueError, KeyError):
            pass
    return out


def score_model(client, model, run_dir, parallel, passes=1, sets=None, label=None):
    """Every case of every set for one model, `passes` times (the gate's reruns, one seed as eval_run keeps);
    appends as it goes, skips what is already scored. A case that errors twice is written as skipped (a fail).
    `sets` scores a subset (default SETS, every set); `label` names the row files instead of the model (s2/gguf_run.py
    keeps a limited pass and a registry tag's rows apart from every other file in the run)."""
    stop = threading.Event()

    def one(case, request, score):
        if stop.is_set():   # the set is ending: queued jobs return at once instead of billing their retries
            return None
        t0, extra = time.time(), {}
        for attempt in (1, 2):
            try:
                if request is None:   # held-out v3: the job's steps in order, stopping at the first failed one
                    ok, why, got, steps = holdout_v3.run_case(
                        case, model, lambda p, b: client.post(p, b, timeout=900))
                else:
                    req = request(case, model)
                    if "not_sent" in req:   # held-out local: Grux 3.3.1 answers this message itself, no model
                        return {"case": case["id"], "family": case["family"], "status": "not_sent",
                                "why": req["not_sent"], "think": suite.THINK}
                    raw = client.post(req["path"], req["body"], timeout=900)
                    if getattr(score, "takes_request", False):   # eval_local's local row: what that turn offered
                        ok, why, got = score(case, raw, req)
                        extra = {"offered": req["offered"], "prompt_tokens": raw.get("prompt_eval_count"),
                                 "out_tokens": raw.get("eval_count"),
                                 "tool_list": "stable" if req["stable"] else "ranked: " + req["why_ranked"]}
                    else:
                        ok, why, got = score(case, raw)
                    steps = None
                break
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(5)
        else:   # a skipped job counts as a fail, as eval_run's do, so a pass file always covers every case ...
            try:   # ... unless the box itself is gone (a spot reclaim fails every call at once): write nothing,
                client.get("/api/tags", timeout=30)   # and the next box reruns the set from here
            except Exception as e2:
                raise BoxGone(f"Ollama stopped answering during {case['id']}: {type(e2).__name__}") from None
            return {"case": case["id"], "family": case["family"], "status": "skipped", "pass": False,
                    "why": "error twice: " + err, "got": None, "s": round(time.time() - t0, 2), "think": suite.THINK}
        row = {"case": case["id"], "family": case["family"], "status": "scored", "pass": ok, "why": why,
               "got": got, "s": round(time.time() - t0, 2), "think": suite.THINK}
        if steps is not None:
            row["steps"] = steps
        row.update(extra)
        return row

    # set by set, its passes together: one model load per context size (v3 runs at 65,536, the rest at 16,384)
    sets = SETS if sets is None else sets
    for (name, (cases_fn, request, score)), k in ((kv, k) for kv in sets.items() for k in range(1, passes + 1)):
        cases = cases_fn()
        path = eval_path(run_dir, label or model, name, k)
        todo = [c for c in cases if c["id"] not in scored(path)]
        if not todo:
            continue
        log(f"{model} {name} pass {k}: {len(todo)} of {len(cases)} cases to score", run_dir)
        skips, seen = [], 0   # skipped rows are written only when the set ends whole (a damaged set reruns them)
        pool = cf.ThreadPoolExecutor(parallel)
        try:
            with open(path, "a") as f:
                for r in pool.map(lambda c: one(c, request, score), todo):
                    if r is None:
                        continue
                    if r["status"] != "not_sent":   # sent jobs only: the early check means the first jobs the model got
                        seen += 1
                    if r["status"] == "skipped":
                        skips.append(r)
                        if len(skips) > skip_max(len(cases)) or (len(todo) > EARLY_ERRORS and len(skips) == seen == EARLY_ERRORS):
                            raise SetDamaged(f"{model} {name} pass {k}: {len(skips)} of {seen} jobs errored twice "
                                             f"with the box up; last: {r['why'][:120]}")
                        continue
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                for r in skips:
                    f.write(json.dumps(r) + "\n")
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        rows = []
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        sent = [r for r in rows if r.get("status") != "not_sent"]   # outside the pass rate, as eval_local writes them
        skipped = sum(r.get("status") == "skipped" for r in sent)
        log(f"{model} {name} pass {k}: {sum(bool(r.get('pass')) for r in sent)}/{len(sent)} pass"
            + (f", {skipped} SKIPPED (counted as fails)" if skipped else "")
            + (f", {len(rows) - len(sent)} not sent (3.3.1 answers them with no model)" if len(rows) > len(sent) else ""),
            run_dir)


def train(box, a, run_dir):
    """Train (fresh, or resumed from the last checkpoint out), pulling checkpoints and the adapter."""
    ckpt_tar, adapter_tar = os.path.join(run_dir, "ckpt.tar"), os.path.join(run_dir, "adapter.tar")
    if os.path.exists(adapter_tar):
        box.put(adapter_tar, "/workspace/adapter.tar")
        code, out = box.sh("cd /workspace && mkdir -p out && tar xf adapter.tar -C out && ls out/adapter", timeout=300)
        log(f"adapter already out: merge only ({out[-80:]})", run_dir)
        cmd = f"{ALLOC} python box_train.py --model /workspace/base --data train.jsonl --out out --merge-only out/adapter"
        if getattr(a, "init_adapter", ""):   # a GRPO adapter: its start adapter goes into the base first
            box.put(a.init_adapter, "/workspace/init.tar")
            code, out = box.sh("cd /workspace && mkdir -p init && tar xf init.tar -C init && ls init/adapter", timeout=300)
            if code != 0:
                log(f"start adapter unpack failed: {out[-200:]}", run_dir)
                return False
            cmd += " --init-adapter init/adapter"
            log(f"stacked merge: {cmd.split('python ', 1)[1]}", run_dir)
    else:
        resume = ""
        if os.path.exists(ckpt_tar):
            box.put(ckpt_tar, "/workspace/ckpt.tar")
            box.sh("cd /workspace && mkdir -p resume && tar xf ckpt.tar -C resume", timeout=300)
            resume = " --resume resume/ckpt"
            log(f"resuming from {json.load(open(ckpt_tar + '.json'))}", run_dir)
        cmd = (f"{ALLOC} python box_train.py --model /workspace/base --data train.jsonl --out out --epochs {a.epochs} "
               f"--rank {a.rank} --accum {a.accum} --lr {a.lr} --save-every {a.save_every} --max-len {a.max_len} "
               f"--micro {a.micro} --micro-tokens {a.micro_tokens} --seed {a.seed}{resume}")
    code, smi = box.sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; "
                       "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader", timeout=60)
    log(f"GPU before training: {' | '.join(smi.strip().splitlines()) or 'no compute apps'}", run_dir)
    box.sb.process.create_session("train")
    from daytona import SessionExecuteRequest
    box.sb.process.execute_session_command("train", SessionExecuteRequest(
        command=f"cd /workspace && {cmd} > train.log 2>&1; echo EXIT=$? >> train.log", run_async=True))
    pulled = json.load(open(ckpt_tar + ".json"))["step"] if os.path.exists(ckpt_tar + ".json") else 0
    while True:
        time.sleep(60)
        code, tail = box.sh("tail -c 3000 /workspace/train.log", timeout=60)
        lines = tail.splitlines()
        steps = [l for l in lines if l.startswith("step ")]
        if steps:
            log(f"train: {steps[-1]}", run_dir)
        ck = [int(m.group(1)) for m in re.finditer(r"^CKPT (\d+)/", tail, re.M)]
        if ck and max(ck) > pulled:
            c2, _ = box.sh("cd /workspace/out && cat ckpt/step.json && tar cf /workspace/ckpt.tar ckpt", timeout=600)
            if c2 == 0:
                box.get("/workspace/ckpt.tar", ckpt_tar + ".part")
                os.replace(ckpt_tar + ".part", ckpt_tar)
                pulled = max(ck)
                json.dump({"step": pulled}, open(ckpt_tar + ".json", "w"))
                log(f"checkpoint {pulled} out ({os.path.getsize(ckpt_tar) / 1e6:.0f} MB)", run_dir)
        if any(l.startswith("ADAPTER DONE") for l in lines) and not os.path.exists(adapter_tar):
            box.sh("cd /workspace/out && tar cf /workspace/adapter.tar adapter", timeout=600)
            box.get("/workspace/adapter.tar", adapter_tar + ".part")
            os.replace(adapter_tar + ".part", adapter_tar)
            log(f"adapter out ({os.path.getsize(adapter_tar) / 1e6:.0f} MB)", run_dir)
            for p in (ckpt_tar, ckpt_tar + ".json"):   # the adapter supersedes the checkpoint (bounded space)
                if os.path.exists(p):
                    os.remove(p)
        done = [l for l in lines if l.startswith("EXIT=")]
        if done:
            ok = done[-1] == "EXIT=0" and "TRAIN DONE" in tail
            log(f"train finished: {done[-1]}; {'merged' if ok else tail[-800:]}", run_dir)
            if not ok:   # the tail above is the last 800 characters; the whole log is the evidence
                dest = os.path.join(run_dir, f"train-fail-{time.strftime('%Y%m%d-%H%M%S')}.log")
                try:
                    box.get("/workspace/train.log", dest)
                    log(f"full train log out: {dest}", run_dir)
                except Exception as e:
                    log(f"full train log not pulled: {type(e).__name__}: {str(e)[:120]}", run_dir)
            return ok


DISK_FLOOR = 20e9   # a download leaves at least this much free on this machine. 20 GB, not 10: 2026-11-18 the
#                    tier packs took this Mac to 0.3 GB free; under 20 GB no model lands here (agreed rule, same day)


def disk_short(dest_dir, nbytes, floor=None):
    """None when `nbytes` fit in dest_dir with `floor` (default DISK_FLOOR) left over, else why not. Measured
    2026-11-17: the Pro run scored every set, then lost its result writing a 22 GB base pack into 23 GB of free space
    (Errno 28)."""
    floor = DISK_FLOOR if floor is None else floor
    free = __import__("shutil").disk_usage(dest_dir).free
    if nbytes + floor > free:
        return f"needs {nbytes / 1e9:.2f} GB plus a {floor / 1e9:.0f} GB floor, {free / 1e9:.2f} GB free"
    return None


def model_bytes(box, name):
    """The model's size as the box's Ollama lists it (0 when it is not listed)."""
    code, out = box.sh(f"ollama list | awk '$1 == \"{name}:latest\" || $1 == \"{name}\" {{print $3, $4}}'", timeout=60)
    try:
        n, unit = out.split()[:2]
        return int(float(n) * {"KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}[unit.upper()])
    except (ValueError, KeyError):
        return 0


def pull_model(box, name, run_dir):
    """The Ollama model as one tar rooted at ~/.ollama/models (s2/pack_ollama.py: Ollama 0.40.8 keeps a
    manifests-v2 symlink to a manifest blob, not the old manifests/ tree), so `tar xf` there on a Mac
    makes `ollama list` show it. Returns what happened in words. Free disk here is checked before the pack (a pack
    of a model that cannot land is box time for nothing) and again with the pack's real size before the download;
    short of space it skips with the reason. Never raises: the scores are already out, a pack is an extra."""
    dest = os.path.join(run_dir, f"ollama-{name}.tar")
    if os.path.exists(dest):
        return "already here"
    try:
        short = disk_short(run_dir, model_bytes(box, name))
        if short:
            log(f"pack {name} SKIPPED before packing: {short}", run_dir)
            return "skipped: " + short
        box.put(os.path.join(HERE, "pack_ollama.py"), "/workspace/pack_ollama.py")
        code, out = box.sh(f"python /workspace/pack_ollama.py {name} /workspace/{name}.tar", timeout=900)
        log(f"pack {name}: exit {code} {out[-80:]}", run_dir)
        if code != 0:
            return f"pack failed: {out[-200:]}"
        code, size = box.sh(f"stat -c %s /workspace/{name}.tar", timeout=60)
        short = disk_short(run_dir, int(size)) if code == 0 and size.strip().isdigit() else "pack size unreadable"
        if short:
            log(f"pull {name} SKIPPED: {short}", run_dir)
            return "skipped: " + short
        t0 = time.time()
        box.get(f"/workspace/{name}.tar", dest + ".part")
        os.replace(dest + ".part", dest)
        log(f"pulled {name}: {os.path.getsize(dest) / 1e9:.2f} GB in {time.time() - t0:.0f} s", run_dir)
        return "pulled"
    except Exception as e:
        if os.path.exists(dest + ".part"):
            os.remove(dest + ".part")
        why = f"{type(e).__name__}: {str(e)[:200]}"
        log(f"pull {name} FAILED, the scores stand: {why}", run_dir)
        return "failed: " + why


def one_box(a, run_dir, tag, base_tag, reservation=None):
    with TrainBox(a.gpu.split(","), "s2-train-" + os.path.basename(run_dir), max_minutes=a.max_minutes,
                  log=lambda m: log(m, run_dir), owner=a.owner, reservation=reservation) as box:
        gpu = box.info["gpu_type"].split(".")[-1].replace("_", "-")
        price = PRICE.get(gpu, max(PRICE.values())) + BOX_EXTRA
        log(f"box {box.info['id'][:8]} {gpu} at ${price:.2f}/h", run_dir)
        t0 = time.time()
        try:
            box.sh("mkdir -p /workspace", timeout=60)
            code, out = box.run_long("boot", BOOT, max_s=1800, poll_s=15)
            log(f"boot exit {code}: {out.strip().splitlines()[-2:] if out.strip() else ''}", run_dir)
            if code != 0:
                return "boot failed", (time.time() - t0) / 3600 * price
            box.put(a.data, "/workspace/train.jsonl")
            box.put(os.path.join(HERE, "box_train.py"), "/workspace/box_train.py")
            code, out = box.run_long("base", "python -c \"from huggingface_hub import snapshot_download as s; "
                                     f"s('{a.model}', local_dir='/workspace/base')\"", max_s=1800, poll_s=15)
            log(f"base weights exit {code}", run_dir)
            if not train(box, a, run_dir):
                return "train failed", (time.time() - t0) / 3600 * price
            if a.until == "train":
                return "done", (time.time() - t0) / 3600 * price
            quants = getattr(a, "quants", None) or ["nvfp4"]
            builds = build_list(tag, base_tag, a.skip_base, quants)
            client = box.ollama()
            every = sets_for(HF_TIER.get(a.model))
            sets = {n: every[n] for n in (getattr(a, "set_names", None) or every)}
            failed, broken = [], []   # refused imports, and builds that imported but did not serve or score whole
            for name, src, q in builds:   # each build imported, then scored, before the next one is imported
                box.sh(f"printf '{MODELFILE.format(src=src)}' > /workspace/Modelfile.{name}", timeout=60)
                flag = "" if q == "none" else f" --quantize {q}"
                code, out = box.run_long(f"create-{name}", f"ollama create {name} -f /workspace/Modelfile.{name}{flag}",
                                         max_s=1800, poll_s=10)
                log(f"import {name} ({q}): exit {code} {out.strip().splitlines()[-2:] if out.strip() else ''}", run_dir)
                if code != 0:
                    failed.append(name)
                    continue
                save_manifest(box, name, run_dir)
                try:   # a build that imports but will not serve costs its own scores only, as a refused import does
                    w0 = time.time()
                    client.post("/api/chat", {"model": name, "stream": False, "think": False,
                                              "messages": [{"role": "user", "content": "hi"}],
                                              "options": {"num_predict": 4}}, timeout=1800)
                    log(f"{name}: warm in {time.time() - w0:.0f} s (the first {q} call loads it and compiles kernels)",
                        run_dir)
                    score_model(client, name, run_dir, a.parallel, a.passes, sets=sets)
                except BoxGone:   # the box itself is going: the next box resumes, as before
                    raise
                except Exception as e:
                    if box.gone():
                        raise
                    log(f"{name}: scoring stopped, the other builds go on: {type(e).__name__}: {str(e)[:200]}", run_dir)
                    broken.append(name)
            if a.pull:   # only the trained model: a base pack is the public base, never worth the disk (Pro, 2026-11-17)
                pull_name = quant_name(tag, quants[0])   # the first --quantize type's, when Ollama imported it
                here = os.path.exists(os.path.join(run_dir, f"ollama-{pull_name}.tar"))   # an earlier box pulled it
                pulled = ("skipped: its import failed" if pull_name in failed and not here else
                          "skipped: its scoring failed" if pull_name in broken and not here else
                          pull_model(box, pull_name, run_dir))
                try:   # a record of the pull must never fail a scored run either
                    json.dump({"model": pull_name, "pull": pulled}, open(os.path.join(run_dir, "pull.json"), "w"))
                except OSError as e:
                    log(f"pull.json not written ({e}); pull: {pulled}", run_dir)
            if failed or broken:   # not done: the run ends non-zero, naming the first; the other builds' scores stand
                why = f"import {failed[0]} failed" if failed else f"scoring {broken[0]} failed"
                return why, (time.time() - t0) / 3600 * price
            return "done", (time.time() - t0) / 3600 * price
        except Exception as e:
            why = f"{type(e).__name__}: {str(e)[:300]}"
            log(f"box lost or step failed: {why}; gone={box.gone()}", run_dir)
            return ("evicted" if box.gone() else "failed: " + why), (time.time() - t0) / 3600 * price


def meter_run(a, args):
    return subprocess.run([sys.executable, a.meter] + args, capture_output=True, text=True)


def exit_code(status):
    """0 only for "done". 6: no box came up for --capacity-wait-hours. 7: every allowed box was reclaimed (the
    checkpoint is kept, a rerun resumes from it). 8: anything else that did not finish (meter refused, train or boot
    failed, not started). All of these used to end 0, so a chain logged "exit 0" for a run that had given up
    (2026-11-20). Before any box: 3 data scan refused, 4 scoring preflight refused, 9 seed refused (seed_conflict)."""
    if status == "done":
        return 0
    if status.startswith("no capacity"):
        return 6
    return 7 if status == "evicted" else 8


def box_loop(a, run_dir, tag, base_tag, spent, box=None, meter=None, waiter=None, clock=time.time):
    """Boxes until the run is done, stopped or out of boxes. Returns (status, spent).

    A box that came up and was reclaimed uses one of --max-boxes (checkpoints keep its progress). A create that
    never came up for lack of capacity uses none: it is settled at 0 hours (nothing ran) and waits in
    capacity.CapacityWait, up to --capacity-wait-hours, then ends "no capacity". --cap bounds the spend throughout.
    Measured 2026-11-20: the old loop spent its 8 attempts on 3 evictions plus 5 creates in about 3 minutes and quit
    a 4B and a 9B run overnight; capacity came back about 7 hours later."""
    import capacity
    box = box or one_box
    meter = meter or (lambda args: meter_run(a, args))
    waiter = waiter or capacity.CapacityWait(getattr(a, "capacity_wait_hours", 12.0))
    status, boxes = "not started", 0
    while boxes < getattr(a, "max_boxes", 8):
        if spent >= a.cap:
            log(f"STOP: cap ${a.cap} reached (${spent:.2f})", run_dir)
            break
        rid, t_box = None, clock()
        if a.meter:   # a shared spend meter, reserved before every box create; exit 3 refuses the box
            gpu = max(a.gpu.split(","), key=lambda g: PRICE.get(g, 0))
            hours = max(0.25, (a.cap - spent) / (PRICE.get(gpu, max(PRICE.values())) + BOX_EXTRA))
            r = meter(["reserve", "--lane", a.meter_lane, "--hours", f"{hours:.3f}", "--gpu", gpu.replace("-", ""),
                       "--purpose", "train"] + (["--charter", a.charter] if a.charter else []))
            if r.returncode != 0:
                log(f"STOP: the spend meter refused the box (exit {r.returncode}): {r.stderr.strip()[:200]}", run_dir)
                status = "meter refused"
                break
            rid = r.stdout.strip()
            if not rid:
                log("STOP: the spend meter returned no reservation id", run_dir)
                status = "meter refused"
                break
        came_up, err, cost, s_ = True, None, None, None
        try:
            status, cost = box(a, run_dir, tag, base_tag, rid)
        except Exception as e:   # a box reclaimed while it starts raises from create (measured 2026-10-22)
            came_up, err, status, cost = False, e, "evicted", 0.0
            log(f"box {boxes + 1} never came up: {type(e).__name__}: {str(e)[:160]}", run_dir)
        finally:   # every way out books and settles once, Ctrl-C and SIGTERM included (review rounds 3 and 4)
            short = not came_up and capacity.is_capacity(err)
            held = (clock() - t_box) / 3600
            if cost is None or getattr(err, "box_created", False):   # interrupted, or a box that billed then failed:
                cost = held * (PRICE.get(max(a.gpu.split(","), key=lambda g: PRICE.get(g, 0)), max(PRICE.values()))
                               + BOX_EXTRA)                           # book its real time against --cap
            spent += cost
            try:
                tmp = os.path.join(run_dir, "spent.json.tmp")
                with open(tmp, "w") as f:   # closed and synced here, so a full disk raises before the replace
                    json.dump({"spent": round(spent, 2)}, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, os.path.join(run_dir, "spent.json"))
            except OSError as we:   # a full disk must not skip the settle below
                log(f"spent.json not written ({we}); spent is ${spent:.2f}", run_dir)
            if rid:   # a shortage created nothing: it settles at the meter's floor, so a long wait books about $0
                try:
                    s_ = meter(["settle", rid, "--hours", f"{capacity.settle_hours(held, short):.4f}"])
                except Exception as me:   # never masks the error that is already on its way out
                    s_ = types.SimpleNamespace(returncode=-1, stderr=f"{type(me).__name__}: {me}")
                if getattr(s_, "returncode", 0) != 0:   # logged here too: an interrupt skips the STOP below
                    log(f"settle of {rid} refused (exit {s_.returncode}): {(s_.stderr or '').strip()[:200]}; the "
                        "reservation counts its full estimate until settled by hand", run_dir)
        if s_ is not None and getattr(s_, "returncode", 0) != 0:   # an unsettled reservation counts all week
            log(f"STOP: the spend meter refused the settle of {rid} (exit {s_.returncode}): "
                f"{(s_.stderr or '').strip()[:200]}", run_dir)
            if status != "done":
                status = "settle refused"
            break
        if short:
            if waiter.wait(lambda s: log(s, run_dir)):
                continue
            status = f"no capacity: no box came up in {waiter.hours:g} h"
            log(f"STOP: {status}", run_dir)
            break
        boxes += 1
        if came_up:
            waiter.reset()
        else:
            time.sleep(30)   # a create error that is not a capacity shortage still uses a box, as before
        log(f"box {boxes}: {status}, spent about ${spent:.2f}", run_dir)
        if status != "evicted":
            break
    return status, spent


def file_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init_adapter_conflict(run_dir, init_adapter):
    """None, or why --init-adapter may not run: it only stacks under an adapter already out (<run>/adapter.tar, merge
    and score; never training), the file must exist, and a run dir scored under one start adapter never scores under
    another (a manifest naming another sha)."""
    if not os.path.exists(os.path.join(run_dir, "adapter.tar")):
        return f"--init-adapter needs {run_dir}/adapter.tar (it stacks under an adapter that is already out)"
    if not os.path.exists(init_adapter):
        return f"--init-adapter {init_adapter} does not exist"
    return stack_conflict(run_dir, file_sha(init_adapter))


def stack_conflict(run_dir, init_sha):
    """None, or why this launch would merge a different model than the run dir already holds: its manifest's
    init_adapter_sha (None: no start adapter) must equal this launch's. Scoring skips cases already scored, so a
    relaunch that merged another model would leave one results dir holding two models."""
    p = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(p):
        return None
    try:
        had = json.load(open(p)).get("init_adapter_sha")
    except (OSError, ValueError) as e:
        return f"{p} unreadable ({type(e).__name__}); which model the run dir holds is unknown"
    if had != init_sha:
        return (f"{run_dir} was merged with start adapter {str(had)[:12]}, this launch says {str(init_sha)[:12]} "
                "(None: no start adapter): score into a new run dir")
    return None


def seed_conflict(run_dir, seed):
    """None, or why a launch into run_dir under `seed` must stop: the run dir already holds a manifest, a checkpoint
    or an adapter made under another seed (a manifest from before --seed, 2026-11-28, ran at 7). Checked here at $0;
    box_train.py's resume_mismatch would only refuse a checkpoint after a box was paid for, and the merge-only path
    (adapter out) never consults the seed."""
    p = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(p):
        return None
    try:
        had = json.load(open(p)).get("seed", 7)
    except (OSError, ValueError) as e:
        return f"{p} unreadable ({type(e).__name__}); the run's seed is unknown"
    if had != seed:
        return f"{run_dir} was launched with seed {had}, this launch says {seed}: relaunch with --seed {had}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True, help="Hugging Face id, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", default="H200,H100",
                    help="first type with capacity wins. Measured 2026-10-22 evening: 34 of 34 sweep boxes came up "
                         "H100 with H100 listed first and were reclaimed every few minutes, while H200 teacher boxes "
                         "ran 1.5 h untouched. Hopper only: the fast kernels are checked against reference there")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=8192, help="chat turns carry about 5,000 tokens of prompt")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--cap", type=float, default=50.0, help="training $40 plus scoring $10")
    ap.add_argument("--max-minutes", type=int, default=300)
    ap.add_argument("--max-boxes", type=int, default=8, help="boxes that came up; a reclaimed one resumes from the "
                    "checkpoint. A create that never came up for lack of capacity does not count")
    ap.add_argument("--capacity-wait-hours", type=float, default=12.0,
                    help="how long to keep retrying creates while the provider has no box ($0 meanwhile); exit 6 after")
    ap.add_argument("--until", choices=["train", "all"], default="all", help="train: stop once the adapter is out")
    ap.add_argument("--passes", type=int, default=3, help="score every set this many times (the charter's reruns)")
    ap.add_argument("--tag", default="", help="Ollama name for the trained model (sweeps need one each)")
    ap.add_argument("--skip-base", action="store_true", help="another run of the sweep scores this base")
    ap.add_argument("--pull", dest="pull", action="store_true",
                    help="also bring the trained model's Ollama pack here, for a Mac's own latency and memory check")
    ap.add_argument("--no-pull", dest="pull", action="store_false",
                    help="the default since 2026-12-01 (held-out local is scored on the box); kept for old launchers")
    ap.add_argument("--micro", type=int, default=8, help="examples per forward pass")
    ap.add_argument("--micro-tokens", type=int, default=48000, help="token ceiling per forward pass")
    ap.add_argument("--seed", type=int, default=7, help="box_train.py --seed: LoRA init and data draws (Gate 1 noise)")
    ap.add_argument("--meter", default="", help="path to a spend meter CLI (reserve/settle) to call around every box")
    ap.add_argument("--meter-lane", default="grux-local")
    ap.add_argument("--charter", default="", help="swing charter file the meter checks before a GPU box")
    ap.add_argument("--owner", default="grux", help="grux.factory owner label on every box")
    ap.add_argument("--data-scan-vocab", default="", help="identity vocabulary files for s2/data_scan.py (colon list)")
    ap.add_argument("--init-adapter", default="", help="adapter.tar merged into the base before the run's own adapter.tar "
                    "(scoring a GRPO result: the start adapter, then the GRPO adapter); needs <run>/adapter.tar")
    ap.add_argument("--quantize", default="nvfp4",
                    help=f"Ollama import types, comma separated ({', '.join(QUANTIZE)}; none: the merge's bf16); "
                         "each build is imported and scored once per type. nvfp4 keeps the plain names, none adds "
                         "-bf16, another type adds -<type>. --pull brings the first type's trained model")
    ap.add_argument("--sets", default="all", help="scoring sets, comma separated, or all (every set for the tier). "
                    "A rerun of the run dir with more sets scores only what is missing")
    ap.set_defaults(pull=False)
    a = ap.parse_args()
    tier = HF_TIER.get(a.model)   # held-out local only for a Grux tier (one_box): its window is the tier's Mac
    lease.install()   # SIGTERM becomes SystemExit from the first create on, so box_loop's finally settles it
    run_dir = os.path.abspath(a.run)
    os.makedirs(run_dir, exist_ok=True)
    a.quants, why = parse_quantize(a.quantize)
    if not why:
        a.set_names, why = parse_sets(a.sets, tier)
    if why:   # before the manifest and before any box: a typo here must cost nothing
        log("STOP: " + why, run_dir)
        sys.exit(8)
    a.data = os.path.abspath(a.data)
    size = a.model.split("-")[-1].lower()
    tag, base_tag = a.tag or f"grux-qwen35-{size}", f"base-qwen35-{size}"
    if a.init_adapter:
        a.init_adapter = os.path.abspath(a.init_adapter)
    why = init_adapter_conflict(run_dir, a.init_adapter) if a.init_adapter else stack_conflict(run_dir, None)
    if why:   # every launch: a run dir scored stacked never rescored bare, nor a bare one stacked
        log("STOP: " + why, run_dir)
        sys.exit(8)
    why = seed_conflict(run_dir, a.seed)
    if why:   # before the manifest is rewritten: a relaunch must not relabel a run, nor merge one seed under another.
        # "STOP:" is what grux-round-watch.py reads as final (paged once, never relaunched); status.json is left as
        # it was, so a finished tier still reads as scored.
        log("STOP: seed refused: " + why, run_dir)
        sys.exit(9)
    json.dump({**vars(a), "tag": tag, "base_tag": base_tag,
               "init_adapter_sha": file_sha(a.init_adapter) if a.init_adapter else None,
               "holdout_sha": "1623e0e7", "think": suite.THINK, "local_window": LOCAL_WINDOW.get(tier),
               "train_rows": sum(1 for _ in open(a.data))}, open(os.path.join(run_dir, "manifest.json"), "w"), indent=1)
    if a.until == "all":   # scoring runs on this machine against the box: prove every set builds before paying
        bad = preflight_sets(a.set_names)
        if bad:
            log("REFUSED scoring preflight: " + " | ".join(bad), run_dir)
            json.dump({"status": "scoring preflight refused: " + " | ".join(bad)},
                      open(os.path.join(run_dir, "status.json"), "w"))
            sys.exit(4)
    if not a.meter:
        sys.exit("no spend meter (--meter): every box needs its own reservation; nothing created")
    import data_scan   # no secret shape or identity term goes into a box (s2/data_scan.py), checked before any create
    ok, msg = data_scan.check(a.data, a.data_scan_vocab or os.environ.get("GRUX_DATA_SCAN_VOCAB", ""),
                              require_vocab=True)   # name your identity terms, or nothing is uploaded
    log(msg, run_dir)
    if not ok:
        json.dump({"status": "data scan refused: " + msg}, open(os.path.join(run_dir, "status.json"), "w"))
        sys.exit(3)
    spent = float(json.load(open(os.path.join(run_dir, "spent.json")))["spent"]) if os.path.exists(
        os.path.join(run_dir, "spent.json")) else 0.0
    status, spent = box_loop(a, run_dir, tag, base_tag, spent)
    json.dump({"status": status}, open(os.path.join(run_dir, "status.json"), "w"))
    for name in sorted(os.listdir(run_dir)):     # a model tar only passes through here on its way to the Mac
        if name.startswith("ollama-") and name.endswith(".part"):
            os.remove(os.path.join(run_dir, name))
    log(f"FINISHED: spent about ${spent:.2f}", run_dir)
    sys.exit(exit_code(status))


if __name__ == "__main__":
    main()
