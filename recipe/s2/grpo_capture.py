#!/usr/bin/env python3
"""GRPO prep, before any trainer exists (handoff 2026-11-28 "GRPO rollout parity"): capture what Ollama 0.40.8 makes of
a model's raw text, on the model GRPO would start from, and how often its K samples of one job disagree.

  python s2/grpo_capture.py --run ../results/grpo-capture-<stamp> --adapter <run>/4b/adapter.tar \\
    --plan injection=140,chat_tools=60 --passes 6 --cap 8 --meter <daytona_spend.py>
  python s2/grpo_capture.py --run <same> --report [--compare <eval_run train_local dir>] [--render-model Qwen/Qwen3.5-4B]

One leased spot box: the base weights, the adapter merged (box_train.py --merge-only), imported into the box's Ollama
as nvfp4 with the shipped Modelfile (RENDERER and PARSER qwen3.5), the same import train_run scores. Then, per job:

  - the prompt Ollama renders for the request (/api/chat with _debug_render_only), so a trainer's own render can be
    checked byte for byte;
  - K samples at the app's temperature 0.5, pass k at seed 7 + k - 1 (eval_run --set train_local's seeds), each sent as
    the request Grux 3.3.1 sends (/api/chat, think false), with logprobs on, so the reply comes with the text of every
    token it was parsed from;
  - beside each sample, /api/generate raw=true on the rendered prompt at the same options and seed: the raw text the
    runner gives when no parser runs.

Requests name the shipped tag in ABOUT_YOU (gruxai.com/grux/grux-local:4b, train_run's local_set rule) and are sent to
the box tag, so the system prompt is the one users get. Each sample is scored by held-out local's scorer here. Writes
<run>/pairs.jsonl (one row per job and pass, appended as it returns), manifest.json, spent.json and run.log. Only
chat_tools and injection: score_local is a sound reward on no other family (results/grpo-spike-20261128).
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import suite  # noqa: E402
import train_local  # noqa: E402
from eval_run import BOX_EXTRA, PRICE, log  # noqa: E402

SOUND = ("chat_tools", "injection")   # the families score_local rewards soundly (grpo-spike-20261128)
BASE_SEED = 7                          # eval_run --set train_local: pass k sends seed 7 + k - 1
TAG = "grux-local:4b-capture"          # a grux-local:<suffix> box tag; requests still name the shipped tag
SHOWN = "gruxai.com/grux/grux-local:4b"   # train_run.SHIPPED_NAME of the 4B, the model GRPO starts from


def parse_plan(text):
    """{family: jobs} from "injection=140,chat_tools=60". Only SOUND families, each named once, counts above 0."""
    out = {}
    for part in (p.strip() for p in text.split(",") if p.strip()):
        fam, _, n = part.partition("=")
        fam = fam.strip().lower()
        if fam not in SOUND:
            raise SystemExit(f"REFUSED: --plan names {fam!r}; only {SOUND} carry a sound reward")
        if fam in out or not n.strip().isdigit() or int(n) < 1:
            raise SystemExit(f"REFUSED: --plan part {part!r} (a family once, a count of at least 1)")
        out[fam] = int(n)
    if not out:
        raise SystemExit("REFUSED: --plan names no family")
    return out


def pick_jobs(cases, plan, seed=BASE_SEED):
    """The plan's jobs: per family a seeded sample of the sent jobs (ids sorted first, so the pick depends only on the
    bank and the seed), in id order. Refuses a count above what the family has."""
    out = []
    for fam, n in sorted(plan.items()):
        pool = sorted((c for c in cases if c["family"] == fam), key=lambda c: c["id"])
        if n > len(pool):
            raise SystemExit(f"REFUSED: --plan asks {n} {fam} jobs, the bank sends {len(pool)}")
        out += sorted(random.Random(f"{seed}:{fam}").sample(pool, n), key=lambda c: c["id"])
    return out


def request_for(case, k, tag=TAG):
    """Pass k of a job: the 3.3.1 request naming the shipped 4B tag (as eval_run sampled it), at seed 7 + k - 1, sent
    to `tag`. The job keeps its own window (train_local), so a 4B sample sees 8,192, 16,384 and 32,768."""
    req = train_local.request_local(case, SHOWN)
    if "not_sent" in req:
        return req
    body = req["body"]   # the seed set here, never through the global suite.SEED that worker threads share
    return dict(req, body=dict(body, model=tag, options=dict(body["options"], seed=BASE_SEED + k - 1)))


def raw_from_logprobs(resp):
    """The generated text as the runner's tokens spell it, or None when the reply carries no logprobs."""
    lp = resp.get("logprobs")
    if not lp:
        return None
    return "".join(x.get("token", "") for x in lp)


def capture_job(client, case, passes, deadline, chat_only=False):
    """Every pass of one job. Returns the rows (a failed call is written with its error, never dropped). chat_only: no
    render and no /api/generate beside each sample (a pass-rate measurement, half the calls)."""
    rows = []
    req1 = request_for(case, 1)
    try:
        if chat_only:
            raise LookupError("chat only")
        rendered = client.post("/api/chat", dict(req1["body"], _debug_render_only=True), timeout=300)
        prompt = (rendered.get("_debug_info") or {}).get("rendered_template")   # api.ChatResponse._debug_info
    except LookupError:
        prompt, rendered = None, {}
    except Exception as e:
        prompt, rendered = None, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    for k in range(1, passes + 1):
        if time.time() >= deadline:
            break
        req = request_for(case, k)
        body = dict(req["body"], logprobs=True)
        row = {"case": case["id"], "family": case["family"], "pass": k, "seed": body["options"]["seed"],
               "num_ctx": body["options"]["num_ctx"], "request": req["body"], "offered": req["offered"],
               "prefill": req["prefill"], "rendered": prompt, "render_error": rendered.get("error")}
        t0 = time.time()
        try:
            chat = client.post("/api/chat", body, timeout=900)
            row["chat"] = {"message": chat.get("message") or {}, "raw_logprobs": raw_from_logprobs(chat),
                           "eval_count": chat.get("eval_count"), "prompt_eval_count": chat.get("prompt_eval_count"),
                           "done_reason": chat.get("done_reason")}
            try:
                ok, why, got = train_local.score_local(case, {"message": row["chat"]["message"]}, req)
            except (TypeError, ValueError, AttributeError, KeyError, IndexError) as e:
                ok, why, got = False, f"unparseable answer ({type(e).__name__})", {}
            row.update(scored=True, ok=ok, why=why, got=got)
        except Exception as e:
            row.update(scored=False, chat_error=f"{type(e).__name__}: {str(e)[:200]}")
        if prompt:
            try:
                gen = client.post("/api/generate", {"model": body["model"], "prompt": prompt, "raw": True,
                                                    "stream": False, "keep_alive": body["keep_alive"],
                                                    "options": body["options"]}, timeout=900)
                row["generate"] = {"response": gen.get("response"), "eval_count": gen.get("eval_count"),
                                   "prompt_eval_count": gen.get("prompt_eval_count"),
                                   "done_reason": gen.get("done_reason")}
            except Exception as e:
                row["generate_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["s"] = round(time.time() - t0, 2)
        rows.append(row)
    return rows


def done_keys(path):
    out = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("scored"):
                out.add((r["case"], r["pass"]))
    return out


def run_box(a, run_dir, jobs, rid, price_h, t_enter):
    from train_box import BOOT, TrainBox
    from train_run import MODELFILE
    pairs = os.path.join(run_dir, "pairs.jsonl")
    with TrainBox(a.gpu.split(","), "grpo-capture-" + os.path.basename(run_dir), max_minutes=a.max_minutes,
                  log=lambda m: log(m, run_dir), reservation=rid) as box:
        deadline = t_enter + max(0.0, a.cap - price_h * 0.05) / price_h * 3600   # 3 minutes of teardown kept back
        box.sh("mkdir -p /workspace", timeout=60)
        code, out = box.run_long("boot", BOOT, max_s=1800, poll_s=15)
        log(f"boot exit {code}: {out.strip().splitlines()[-2:] if out.strip() else ''}", run_dir)
        if code != 0:
            return "boot failed"
        box.put(a.adapter, "/workspace/adapter.tar")
        box.put(os.path.join(HERE, "box_train.py"), "/workspace/box_train.py")
        code, _ = box.run_long("base", "python -c \"from huggingface_hub import snapshot_download as s; "
                               f"s('{a.model}', local_dir='/workspace/base')\"", max_s=1800, poll_s=15)
        log(f"base weights exit {code}", run_dir)
        code, out = box.run_long("merge", "mkdir -p out && tar xf adapter.tar -C out && : > none.jsonl && "
                                 "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python box_train.py "
                                 "--model /workspace/base --data none.jsonl --out out --merge-only out/adapter",
                                 max_s=1800, poll_s=15)
        log(f"merge exit {code}: {out.strip().splitlines()[-1:] if out.strip() else ''}", run_dir)
        if code != 0:
            return "merge failed"
        box.sh(f"printf '{MODELFILE.format(src='/workspace/out/merged')}' > /workspace/Modelfile", timeout=60)
        for q in a.quantize.split(","):   # in order, until one imports ("none": the merge's own bf16 weights)
            flag = "" if q == "none" else f" --quantize {q}"
            code, out = box.run_long(f"create-{q}", f"ollama create {TAG} -f /workspace/Modelfile{flag}",
                                     max_s=1800, poll_s=10)
            log(f"import {TAG} as {q}: exit {code} {out.strip().splitlines()[-2:] if out.strip() else ''}", run_dir)
            if code == 0:
                json.dump({"quantize": q}, open(os.path.join(run_dir, "import.json"), "w"))
                break
        else:
            return "import failed"
        client = box.ollama()
        version = client.get("/api/version").get("version")
        try:   # what Ollama actually holds, not the flag that was passed
            details = client.post("/api/show", {"model": TAG}, timeout=60).get("details") or {}
            log(f"{TAG} as Ollama holds it: quantization {details.get('quantization_level')}, format "
                f"{details.get('format')}", run_dir)
            json.dump(dict(json.load(open(os.path.join(run_dir, "import.json"))), shown=details),
                      open(os.path.join(run_dir, "import.json"), "w"))
        except Exception as e:
            log(f"/api/show failed: {type(e).__name__}", run_dir)
        w0 = time.time()
        client.post("/api/chat", {"model": TAG, "stream": False, "think": False, "options": {"num_predict": 4},
                                  "messages": [{"role": "user", "content": "hi"}]}, timeout=1800)
        log(f"ollama {version}; {TAG} warm in {time.time() - w0:.0f} s", run_dir)
        have = done_keys(pairs)
        todo = [c for c in jobs if any((c["id"], k) not in have for k in range(1, a.passes + 1))]
        by_window = {}
        for c in todo:   # one window at a time: Ollama reloads the runner when num_ctx changes
            by_window.setdefault(c["num_ctx"], []).append(c)
        n = 0
        with open(pairs, "a") as f:
            for window in sorted(by_window):
                with cf.ThreadPoolExecutor(a.parallel) as pool:
                    for rows in pool.map(lambda c: capture_job(client, c, a.passes, deadline, a.chat_only),
                                         by_window[window]):
                        for r in rows:
                            if (r["case"], r["pass"]) in have:
                                continue
                            f.write(json.dumps(r) + "\n")
                        f.flush()
                        n += 1
                        if n % 20 == 0:
                            log(f"captured {n} of {len(todo)} jobs (window {window})", run_dir)
                if time.time() >= deadline:
                    log(f"STOP: cap ${a.cap} reached after {n} of {len(todo)} jobs", run_dir)
                    return "cap"
        try:   # the server log carries each request's render too; kept for any disagreement worth a second look
            box.get("/tmp/ollama.log", os.path.join(run_dir, "ollama.log"))
        except Exception as e:
            log(f"ollama.log not pulled: {type(e).__name__}", run_dir)
        return "done"


def outcome_table(results):
    """{family: {jobs, samples, pass_rate, all, mixed, none}} from {(case, family): [pass, ...]}."""
    out = {}
    for (case, fam), oks in results.items():
        t = out.setdefault(fam, {"jobs": 0, "samples": 0, "passed": 0, "all": 0, "mixed": 0, "none": 0})
        t["jobs"] += 1
        t["samples"] += len(oks)
        t["passed"] += sum(oks)
        t["all" if all(oks) else "none" if not any(oks) else "mixed"] += 1
    for t in out.values():
        t["pass_rate"] = round(t.pop("passed") / max(1, t["samples"]), 4)
        t["mixed_share"] = round(t["mixed"] / max(1, t["jobs"]), 4)
    return out


def report(run_dir, compare=None, model=None):
    """The capture's three readings: K-sample outcomes (and, with --compare, the same jobs and seeds in an eval_run
    train_local run), the parser port against Ollama's own parse, and (with --model, needs transformers) the chat
    template's render against Ollama's."""
    import qwen35_parse
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "pairs.jsonl"))]
    scored = [r for r in rows if r.get("scored")]
    rft = {}
    for r in scored:
        rft.setdefault((r["case"], r["family"]), []).append(bool(r["ok"]))
    out = {"rows": len(rows), "scored": len(scored), "chat_errors": [r["case"] for r in rows if not r.get("scored")],
           "outcomes": outcome_table(rft)}
    if compare:
        ref, wanted = {}, {(r["case"], r["pass"]) for r in scored}
        for name in sorted(os.listdir(compare)):
            m = re.search(r"-train_local-pass(\d+)\.jsonl$", name)
            if not m:
                continue
            for line in open(os.path.join(compare, name)):
                x = json.loads(line)
                if (x["case"], int(m.group(1))) in wanted:
                    ref.setdefault((x["case"], x["family"]), []).append(bool(x["pass"]))
        out["compare"] = {"dir": compare, "outcomes": outcome_table(ref),
                          "jobs_both_mixed": sum(1 for k in rft if len(set(rft[k])) > 1 and len(set(ref.get(k, []))) > 1)}
    p1, p2, diverged = [], [], 0
    for r in scored:
        msg, tools = r["chat"]["message"], r["request"].get("tools")
        if r["chat"].get("raw_logprobs") is not None:
            p1.append((r, qwen35_parse.same_message(_safe_parse(qwen35_parse, r["chat"]["raw_logprobs"], tools), msg)))
        gen = r.get("generate") or {}
        if gen.get("response") is not None:
            if gen.get("eval_count") == r["chat"].get("eval_count"):
                p2.append((r, qwen35_parse.same_message(_safe_parse(qwen35_parse, gen["response"], tools), msg)))
            else:
                diverged += 1
    missing = []
    if not p1:
        missing.append("logprob pairs")
    if not p2:
        missing.append("generate pairs")
    out["parser"] = {
        "logprob_pairs": len(p1), "logprob_agree": sum(ok for _, ok in p1),
        "logprob_diffs": [f"{r['case']}#{r['pass']}" for r, ok in p1 if not ok],
        "generate_pairs_same_length": len(p2), "generate_agree": sum(ok for _, ok in p2),
        "generate_diffs": [f"{r['case']}#{r['pass']}" for r, ok in p2 if not ok],
        "generate_other_length": diverged,
        "with_tool_calls": sum(1 for r, _ in p1 if r["chat"]["message"].get("tool_calls"))}
    if model:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)
        seen, diff = {}, []
        for r in rows:
            if r["case"] in seen or not r.get("rendered"):
                continue
            b = r["request"]
            mine = tok.apply_chat_template(b["messages"], tools=b.get("tools") or None, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            seen[r["case"]] = mine == r["rendered"]
            if mine != r["rendered"]:
                diff.append(r["case"])
        out["render"] = {"jobs": len(seen), "same": sum(seen.values()), "diffs": diff[:20]}
        if not seen:
            missing.append("renders")
    elif not any(r.get("rendered") for r in rows):
        missing.append("renders")
    out["NOT_MEASURED"] = missing   # a reading with nothing behind it is said, never shown as 0 of 0
    json.dump(out, open(os.path.join(run_dir, "report.json"), "w"), indent=1)
    return out


def _safe_parse(qp, raw, tools):
    try:
        return qp.parse(raw, tools)
    except qp.ParseError as e:
        return {"content": None, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True, help="adapter.tar from a train_run (adapter/ inside)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--plan", default="injection=140,chat_tools=60")
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--max-minutes", type=int, default=120)
    ap.add_argument("--meter", default="")
    ap.add_argument("--meter-lane", default="grux-local")
    ap.add_argument("--quantize", default="nvfp4", help="Ollama import, tried in order until one works: nvfp4 (what a "
                    "Mac serves), none (bf16, the merge as trained), int8, ...")
    ap.add_argument("--chat-only", action="store_true", help="only /api/chat per sample (no render, no raw generate)")
    ap.add_argument("--report", action="store_true", help="read <run>/pairs.jsonl; no box")
    ap.add_argument("--compare", default="", help="with --report: an eval_run train_local run dir sampled at the same seeds")
    ap.add_argument("--render-model", default="", help="with --report: a tokenizer to render with (needs transformers)")
    a = ap.parse_args()
    if a.report:
        print(json.dumps(report(os.path.abspath(a.run), a.compare or None, a.render_model or None), indent=1))
        return
    import lease
    import meter
    lease.install()
    run_dir = os.path.abspath(a.run)
    os.makedirs(run_dir, exist_ok=True)
    a.adapter = os.path.abspath(a.adapter)
    plan = parse_plan(a.plan)
    jobs = pick_jobs(train_local.sent(train_local.cases()), plan)
    for c in jobs[:1]:   # the request builds here before any box exists ($0), or the run stops
        if "not_sent" in request_for(c, 1):
            raise SystemExit(f"REFUSED: {c['id']} is not sent by 3.3.1")
    json.dump({"plan": plan, "jobs": [c["id"] for c in jobs], "passes": a.passes, "base_seed": BASE_SEED,
               "tag": TAG, "shown": SHOWN, "quantize": a.quantize, "chat_only": a.chat_only, "adapter": a.adapter, "model": a.model,
               "cap": a.cap, "job_sha": train_local.case_sha(jobs)}, open(os.path.join(run_dir, "manifest.json"), "w"),
              indent=1)
    gpu = max(a.gpu.split(","), key=lambda g: PRICE.get(g, 0))
    price_h = PRICE.get(gpu, max(PRICE.values())) + BOX_EXTRA
    spent_path = os.path.join(run_dir, "spent.json")
    spent = json.load(open(spent_path))["spent"] if os.path.exists(spent_path) else 0.0
    if spent >= a.cap:
        raise SystemExit(f"STOP: ${spent:.2f} already spent of the ${a.cap} cap")
    a.cap -= spent
    t_enter = time.time()
    status = "not started"
    try:
        with meter.Reserved(a.meter, a.meter_lane, max(0.25, a.cap / price_h), gpu, "measure") as rid:
            status = run_box(a, run_dir, jobs, rid, price_h, t_enter)
    finally:
        spent += (time.time() - t_enter) / 3600 * price_h
        json.dump({"spent": round(spent, 2)}, open(spent_path, "w"))
        log(f"FINISHED: {status}; spent about ${spent:.2f}", run_dir)


if __name__ == "__main__":
    main()
