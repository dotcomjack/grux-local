#!/usr/bin/env python3
"""GRPO run (s2/grpo_box.py on a leased spot box), from a train_run adapter, with held-out local's scorer as the reward.

  DAYTONA_API_KEY=<your key> python s2/grpo_run.py --run ../results/grpo-<stamp> --init-adapter <run>/4b/adapter.tar \\
    --steps 6 --cap 13 --meter <daytona_spend.py> --charter <charter.json> [--families injection] [--save-every 2]

The jobs are train_local's sent jobs in chat_tools and injection (the only families score_local rewards soundly), each
the request Grux 3.3.1 sends with the shipped 4B's name in ABOUT_YOU (the requests eval_run sampled for the RFT round),
written once to <run>/jobs.jsonl and checked by s2/data_scan.py before anything is uploaded. The box gets the jobs, the
start adapter, grpo_box.py, the parser port and the six scorer modules (no Grux source: score_local reads only the job).
Boxes, the spend meter, capacity waits and spent.json are train_run.box_loop's; a reclaimed box resumes from the last
checkpoint pulled out. A box also stops itself when the run's --cap would be passed (box_loop checks only between boxes).
Pulls out metrics.jsonl, the box log, checkpoints and, at the end, adapter.tar.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import train_local  # noqa: E402
from eval_run import BOX_EXTRA, PRICE, log  # noqa: E402

SOUND = ("chat_tools", "injection")
# The library versions every GRPO measurement was taken on (capture, memory proof, parity boxes, 2026-12-05 boot lines:
# torch 2.11.0+cu128, transformers 5.26.0, peft 0.22.0, triton 3.9.0, fla 0.6.1). train_box.BOOT upgrades to whatever is
# newest; a release between the parity run and a training run would void the parity proof, so GRPO boxes pin them.
PINS = (("'transformers>=4.57' peft", "'transformers==5.26.0' 'peft==0.22.0'"),
        ("--break-system-packages flash-linear-attention", "--break-system-packages 'flash-linear-attention==0.6.1'"),
        ("'triton>=3.7.1'", "'triton==3.9.0'"))


def pinned_boot(boot):
    """train_box.BOOT with PINS applied; refuses if any pin no longer finds its text (BOOT changed under it)."""
    for old, new in PINS:
        if boot.count(old) != 1:
            raise SystemExit(f"REFUSED: train_box.BOOT no longer holds {old!r}; update grpo_run.PINS")
        boot = boot.replace(old, new)
    return boot
SHOWN = "gruxai.com/grux/grux-local:4b"   # train_run.SHIPPED_NAME of the 4B: what ABOUT_YOU names on a user's Mac
SCORER = ["suite.py", "local_turn.py", "s2/rules.py", "s2/holdout.py", "s2/holdout_v2.py", "s2/holdout_local.py"]
CODE = ["s2/grpo_box.py", "s2/qwen35_parse.py"] + SCORER


def reference_counts(run_dir):
    """{case id: (request body without its model, Ollama's prompt_eval_count)} from an eval_run train_local run's
    pass 1 file(s)."""
    out = {}
    for name in sorted(os.listdir(run_dir)) if run_dir else []:
        if re.search(r"-train_local(-pass1)?\.jsonl$", name):
            for line in open(os.path.join(run_dir, name)):
                r = json.loads(line)
                if r.get("status") == "scored" and r.get("prompt_tokens"):
                    out[r["case"]] = (dict(r["request"], model=None), r["prompt_tokens"])
    return out


def build_jobs(cases, families=SOUND, counts=None):
    """One job per sent train_local case in `families`: the case (the scorer's input), the request's messages and tools,
    and what that turn offered; with `counts` (reference_counts), Ollama's own prompt token count when the reference
    run sent this exact request. Refuses any family outside SOUND."""
    bad = sorted(set(families) - set(SOUND))
    if bad:
        raise SystemExit(f"REFUSED: {bad}: score_local is a sound reward only on {SOUND}")
    out = []
    for c in cases:
        if c["family"] not in families:
            continue
        req = train_local.request_local(c, SHOWN)
        if "not_sent" in req:
            continue
        b = req["body"]
        job = {"id": c["id"], "family": c["family"], "case": c, "messages": b["messages"], "tools": b.get("tools") or [],
               "offered": req["offered"], "prefill": req["prefill"], "options": b["options"]}
        ref = (counts or {}).get(c["id"])
        if ref and ref[0] == dict(b, model=None):   # the same bytes but the model field: Ollama's count holds
            job["prompt_tokens"] = ref[1]
        out.append(job)
    return out


def ids_conflict(jobs_path, a):
    """None, or why --holdout / --eval-ids cannot run: an id not in the jobs file, or a trained run evaluated after
    training on jobs it was not kept from (a held-out reading of training jobs)."""
    if not (getattr(a, "holdout", "") or getattr(a, "eval_ids", "")):
        return None
    known = {json.loads(l).get("id") for l in open(jobs_path) if l.strip()}
    sets = {}
    for k in ("holdout", "eval_ids"):
        path = getattr(a, k, "")
        if path:
            sets[k] = [x.strip() for x in open(path) if x.strip()]
            bad = [x for x in sets[k] if x not in known]
            if bad:
                return f"--{k.replace('_', '-')} names {len(bad)} ids not in {jobs_path} ({bad[:3]})"
    if getattr(a, "eval_after", "") and a.steps and not set(sets.get("eval_ids", [])) <= set(sets.get("holdout", [])):
        return "--eval-after on a trained run needs every --eval-ids job in --holdout (else it reads training jobs)"
    return None


def jobs_families(path):
    return {json.loads(l)["family"] for l in open(path) if l.strip()}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


TRAIN_SETTINGS = ("model", "prompts", "group", "lr", "beta", "rank", "max_new", "seed", "families", "save_every",
                  "rollout", "holdout_sha")
STALL_S = 20 * 60   # the trainer's log has not changed for this long: it is hung, not slow


def box_args(a, resume):
    return (f"--model /workspace/base --init-adapter /workspace/init/adapter --init-sha {a.init_adapter_sha} "
            f"--jobs jobs.jsonl --out out "
            f"--steps {a.steps} --prompts {a.prompts} --group {a.group} --lr {a.lr} --beta {a.beta} --rank {a.rank} "
            f"--max-new {a.max_new} --save-every {a.save_every} --seed {a.seed} --rollout {a.rollout} "
            f"--gen-batch {a.gen_batch} --padding-tol {a.padding_tol}"
            + (" --holdout holdout.txt" if a.holdout else "") + (" --eval-ids eval-ids.txt" if a.eval_ids else "")
            + (f" --eval-before {a.eval_before}" if a.eval_before else "")
            + (f" --eval-after {a.eval_after}" if a.eval_after else "") + (" --resume resume/ckpt" if resume else ""))


def run_conflict(old, a):
    """None, or why a launch into a run dir must stop: the start adapter, the base or any training setting differs
    from the run's manifest (a checkpoint's LoRA trained on one start model must never resume on another). --steps and
    --cap may change (a run can be extended)."""
    if not old:
        return None
    bad = [f"{k} {old.get(k)!r} then, {getattr(a, k)!r} now" for k in TRAIN_SETTINGS if old.get(k) != getattr(a, k)]
    if old.get("init_adapter_sha") != a.init_adapter_sha:
        bad.append(f"start adapter sha {str(old.get('init_adapter_sha'))[:12]} then, {a.init_adapter_sha[:12]} now")
    return ("this run dir was started with other settings: " + "; ".join(bad)) if bad else None


def merge_metrics(path, new_path, key=lambda r: r["step"]):
    """The run's metrics.jsonl, one line per step (eval.jsonl: per phase, sampler and job): rows already here, then
    each box's, the later box winning a key."""
    rows = {}
    for p in (path, new_path):
        if os.path.exists(p):
            for line in open(p):
                try:
                    r = json.loads(line)
                    rows[key(r)] = r
                except (ValueError, KeyError, TypeError):
                    pass
    with open(path + ".tmp", "w") as f:
        for k in sorted(rows):
            f.write(json.dumps(rows[k]) + "\n")
    os.replace(path + ".tmp", path)


def code_provenance(shas):
    """{head, dirty, files, files_sha}: git HEAD, the uploaded files with uncommitted changes, each file's sha256, and
    one sha over all of them, so a run proves which code it ran."""
    import hashlib
    recipe = os.path.dirname(HERE)
    git = lambda *x: subprocess.run(["git", "-C", recipe, *x], capture_output=True, text=True).stdout.strip()
    dirty = [rel for rel in shas if git("status", "--porcelain", "--", rel)]
    allsha = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(shas.items())).encode()).hexdigest()[:16]
    return {"head": git("rev-parse", "--short", "HEAD") or "unknown", "dirty": dirty, "files": shas,
            "files_sha": allsha}


def spent_so_far(run_dir):
    p = os.path.join(run_dir, "spent.json")
    return float(json.load(open(p))["spent"]) if os.path.exists(p) else 0.0


def pull(box, run_dir, names, rename=None):
    """Best effort: each file out of the box beside the run (metrics merged by step; `rename` maps a box path to a
    local name). Never raises."""
    for name in names:
        dest = os.path.join(run_dir, (rename or {}).get(name, os.path.basename(name)))
        try:
            box.get("/workspace/" + name, dest + ".part")
            if name.endswith("metrics.jsonl"):
                merge_metrics(dest, dest + ".part")
                os.remove(dest + ".part")
            elif name.endswith("eval.jsonl"):
                merge_metrics(dest, dest + ".part", key=lambda r: (r["phase"], r["mode"], r["id"]))
                os.remove(dest + ".part")
            else:
                os.replace(dest + ".part", dest)
        except Exception as e:
            log(f"{name} not pulled: {type(e).__name__}: {str(e)[:120]}", run_dir)


def one_box(a, run_dir, tag, base_tag, reservation=None):
    from train_box import BOOT, TrainBox
    from daytona import SessionExecuteRequest
    ckpt_tar = os.path.join(run_dir, "ckpt.tar")
    spent_before = spent_so_far(run_dir)   # box_loop rewrites spent.json after every box
    log_name = {"grpo.log": f"grpo.box{1 + sum(n.startswith('grpo.box') for n in os.listdir(run_dir))}.log"}
    with TrainBox(a.gpu.split(","), "s2-grpo-" + os.path.basename(run_dir), max_minutes=a.max_minutes,
                  log=lambda m: log(m, run_dir), owner=a.owner, reservation=reservation) as box:
        gpu = box.info["gpu_type"].split(".")[-1].replace("_", "-")
        price = PRICE.get(gpu, max(PRICE.values())) + BOX_EXTRA
        t0 = time.time()
        stop_at = t0 + max(0.0, a.cap - spent_before - price * 0.05) / price * 3600   # 3 minutes of teardown kept back
        cost = lambda: (time.time() - t0) / 3600 * price
        log(f"box {box.info['id'][:8]} {gpu} at ${price:.2f}/h; stops itself at ${a.cap - spent_before:.2f}", run_dir)

        def over():   # checked after every setup phase too: a box with little cap left must not spend it on setup
            if time.time() >= stop_at:
                log(f"STOP: cap ${a.cap} reached inside the box during setup", run_dir)
                return True
            return False
        try:
            box.sh("mkdir -p /workspace/init", timeout=60)
            code, out = box.run_long("boot", pinned_boot(BOOT), max_s=1800, poll_s=15)
            log(f"boot exit {code}: {out.strip().splitlines()[-2:] if out.strip() else ''}", run_dir)
            if code != 0:
                return "boot failed", cost()
            if over():
                return "cap", cost()
            box.put(os.path.join(run_dir, "jobs.jsonl"), "/workspace/jobs.jsonl")
            box.put(a.init_adapter, "/workspace/init/adapter.tar")
            for name, path in (("holdout.txt", a.holdout), ("eval-ids.txt", a.eval_ids)):
                if path:
                    box.put(path, "/workspace/" + name)
            shas = {}
            for rel in CODE:
                path = os.path.join(os.path.dirname(HERE), rel)
                shas[rel] = sha(path)   # what this box runs, whatever the commit says
                box.put(path, "/workspace/" + os.path.basename(rel))
            prov = code_provenance(shas)
            log(f"code uploaded: HEAD {prov['head']}, {'DIRTY ' + str(prov['dirty']) if prov['dirty'] else 'clean'}, "
                f"files sha256 {prov['files_sha']}", run_dir)
            json.dump(prov, open(os.path.join(run_dir, f"code-{log_name['grpo.log'].split('.')[1]}.json"), "w"), indent=1)
            code, _ = box.run_long("base", "python -c \"from huggingface_hub import snapshot_download as s; "
                                   f"s('{a.model}', local_dir='/workspace/base')\" && tar xf init/adapter.tar -C init",
                                   max_s=1800, poll_s=15)
            log(f"base weights and start adapter exit {code}", run_dir)
            if code != 0:
                return "base or start adapter failed", cost()
            if over():
                return "cap", cost()
            from train_run import MODELFILE   # Ollama's own renderer for every prompt: the base imported as train_run does
            box.sh(f"printf '{MODELFILE.format(src='/workspace/base')}' > /workspace/Modelfile", timeout=60)
            code, out = box.run_long("render-model", "ollama create render-check -f /workspace/Modelfile "
                                     "--quantize nvfp4", max_s=1800, poll_s=10)
            log(f"render-check import exit {code}", run_dir)
            if code != 0:
                return "render-check import failed", cost()
            if over():
                return "cap", cost()
            resume = os.path.exists(ckpt_tar)
            if resume:
                box.put(ckpt_tar, "/workspace/ckpt.tar")
                code, out = box.sh("cd /workspace && mkdir -p resume && tar xf ckpt.tar -C resume && "
                                   "cat resume/ckpt/step.json", timeout=300)
                if code != 0:
                    return f"checkpoint unpack failed: {out[-200:]}", cost()
                log(f"resuming from {out.strip()[-200:]}", run_dir)
            box.sb.process.create_session("grpo")
            box.sb.process.execute_session_command("grpo", SessionExecuteRequest(
                command=f"cd /workspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python grpo_box.py "
                        f"{box_args(a, resume)} > grpo.log 2>&1; echo EXIT=$? >> grpo.log", run_async=True))
            try:
                pulled = json.load(open(ckpt_tar + ".json"))["step"]
            except (OSError, ValueError, KeyError):
                pulled = 0
            last, last_tail, changed = None, None, time.time()
            while True:
                time.sleep(30)
                code, tail = box.sh("tail -c 4000 /workspace/grpo.log", timeout=60)
                if tail != last_tail:
                    last_tail, changed = tail, time.time()
                lines = tail.splitlines()
                steps = [l for l in lines if l.startswith(("step ", "MEM ", "logprob check", "RENDER CHECK", "REFUSED",
                                                           "left-padding check", "GEN OOM"))
                         or (l.startswith("EVAL ") and ": pass " in l)]
                new = steps[steps.index(last) + 1:] if last in steps else steps[-3:]
                for l in new:
                    log(f"grpo: {l}", run_dir)
                last = steps[-1] if steps else last
                ck = [int(m.group(1)) for m in re.finditer(r"^CKPT (\d+)/", tail, re.M)]
                if ck and max(ck) > pulled:
                    if box.sh("cd /workspace/out && tar cf /workspace/ckpt.tar ckpt", timeout=600)[0] == 0:
                        box.get("/workspace/ckpt.tar", ckpt_tar + ".part")
                        os.replace(ckpt_tar + ".part", ckpt_tar)
                        pulled = max(ck)
                        json.dump({"step": pulled}, open(ckpt_tar + ".json", "w"))
                        log(f"checkpoint {pulled} out", run_dir)
                        pull(box, run_dir, ["out/metrics.jsonl", "out/eval.jsonl"])
                done = [l for l in lines if l.startswith("EXIT=")]
                stalled = time.time() - changed >= STALL_S
                if done or stalled or time.time() >= stop_at:
                    break
            if not done:
                log(f"STOP: {'the trainer log has not changed for 20 minutes' if stalled else f'cap ${a.cap} reached inside the box'}; "
                    "stopping the trainer", run_dir)
                box.sh("pkill -f grpo_box.py", timeout=60)
                time.sleep(5)
            pull(box, run_dir, ["grpo.log", "out/metrics.jsonl", "out/render_check.json", "out/eval.jsonl"], log_name)
            ok = bool(done) and done[-1] == "EXIT=0" and "GRPO DONE" in tail
            if ok:
                box.sh("cd /workspace/out && tar cf /workspace/adapter.tar adapter", timeout=600)
                box.get("/workspace/adapter.tar", os.path.join(run_dir, "adapter.tar"))
                log(f"adapter out ({os.path.getsize(os.path.join(run_dir, 'adapter.tar')) / 1e6:.0f} MB)", run_dir)
            log(f"grpo finished: {done[-1] if done else 'stalled' if stalled else 'stopped at the cap'}", run_dir)
            return ("done" if ok else "grpo failed" if done else "grpo stalled" if stalled else "cap"), cost()
        except Exception as e:
            why = f"{type(e).__name__}: {str(e)[:300]}"
            gone = box.gone()
            log(f"box lost or step failed: {why}; gone={gone}", run_dir)
            if not gone:
                pull(box, run_dir, ["grpo.log", "out/metrics.jsonl", "out/eval.jsonl"], log_name)
            return ("evicted" if gone else "failed: " + why), cost()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init-adapter", required=True, help="adapter.tar of the start model (adapter/ inside)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--families", default="chat_tools,injection",
                    help="which sound families to draw from (on the rft model chat_tools was mixed 0 of 60 jobs, "
                         "injection 76 of 140: grpo-capture-20261205)")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5, help="LoRA scale; the full run picks it after a short sweep")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=2, help="checkpoint every N steps: a reclaimed box resumes there")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rollout", choices=["batched", "serial"], default="batched")
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--padding-tol", type=float, default=0.10, help="grpo_box's left-padding tripwire (1: report only)")
    ap.add_argument("--holdout", default="", help="job ids (one per line) never drawn for training")
    ap.add_argument("--eval-ids", default="", help="job ids (one per line) sampled and scored before/after training")
    ap.add_argument("--eval-before", default="", help="sampler modes evaluated before training (serial,batched)")
    ap.add_argument("--eval-after", default="", help="sampler modes evaluated after training")
    ap.add_argument("--prompt-tokens-from", default="", help="an eval_run train_local run of the same requests: each "
                    "job carries Ollama's own prompt token count from it, checked against the trainer's tokenizer")
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--max-minutes", type=int, default=120)
    ap.add_argument("--max-boxes", type=int, default=3)
    ap.add_argument("--capacity-wait-hours", type=float, default=2.0)
    ap.add_argument("--meter", default="")
    ap.add_argument("--meter-lane", default="grux-local")
    ap.add_argument("--charter", default="")
    ap.add_argument("--owner", default="grux")
    ap.add_argument("--data-scan-vocab", default="")
    a = ap.parse_args()
    if a.save_every < 1 and a.max_boxes > 1:
        sys.exit("REFUSED: --save-every 0 with --max-boxes over 1: a reclaimed box would restart at step 0")
    families = tuple(sorted({f.strip() for f in a.families.split(",") if f.strip()}))
    if not families or set(families) - set(SOUND):
        sys.exit(f"REFUSED: --families {a.families!r}: name one or more of {SOUND}")
    a.families = ",".join(families)
    import data_scan
    import lease
    from train_run import box_loop, exit_code
    run_dir = os.path.abspath(a.run)
    os.makedirs(run_dir, exist_ok=True)
    a.init_adapter = os.path.abspath(a.init_adapter)
    a.init_adapter_sha = sha(a.init_adapter)
    for k in ("holdout", "eval_ids"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    a.holdout_sha = sha(a.holdout) if a.holdout else None
    jobs_path = os.path.join(run_dir, "jobs.jsonl")
    man_path = os.path.join(run_dir, "manifest.json")
    old = json.load(open(man_path)) if os.path.exists(man_path) else None
    why = run_conflict(old, a)   # at $0, before any box and before the manifest is rewritten
    if why:
        sys.exit("REFUSED: " + why)
    if not os.path.exists(jobs_path):
        jobs = build_jobs(train_local.sent(train_local.cases()), families,
                          reference_counts(os.path.abspath(a.prompt_tokens_from)) if a.prompt_tokens_from else None)
        with open(jobs_path, "w") as f:
            for j in jobs:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
    if old and old.get("jobs_sha") != sha(jobs_path):
        sys.exit(f"REFUSED: {jobs_path} is not the file this run started with")
    lacking = sum(json.loads(l).get("prompt_tokens") is None for l in open(jobs_path) if l.strip())
    if lacking:   # the box's token-count guard must check every job, never 0 of 0
        sys.exit(f"REFUSED: {lacking} jobs in {jobs_path} carry no Ollama prompt token count: start a new run dir "
                 "with --prompt-tokens-from <an eval_run train_local run of the same requests>")
    why = ids_conflict(jobs_path, a)   # $0, before any box: the box would only find out after boot and render
    if why:
        sys.exit("REFUSED: " + why)
    held = jobs_families(jobs_path)   # every launch: a jobs file left by a first launch that stopped early included
    if held != set(families):
        sys.exit(f"REFUSED: {jobs_path} holds {sorted(held)} jobs, --families says {list(families)}")
    if not a.meter:
        sys.exit("no spend meter (--meter): every box needs its own reservation; nothing created")
    ok, msg = data_scan.check(jobs_path, a.data_scan_vocab or os.environ.get("GRUX_DATA_SCAN_VOCAB", ""),
                              require_vocab=True)
    log(msg, run_dir)
    if not ok:
        sys.exit(3)
    lease.install()
    json.dump({**vars(a), "jobs_sha": sha(jobs_path), "jobs": sum(1 for _ in open(jobs_path))},
              open(man_path, "w"), indent=1)
    status, spent = box_loop(a, run_dir, "grpo", "start", spent_so_far(run_dir), box=one_box)
    json.dump({"status": status}, open(os.path.join(run_dir, "status.json"), "w"))
    log(f"FINISHED: {status}; spent about ${spent:.2f}", run_dir)
    sys.exit(exit_code(status))


if __name__ == "__main__":
    main()
