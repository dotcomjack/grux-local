#!/usr/bin/env python3
"""Runs INSIDE the training box. GRPO on Grux's train_local jobs with held-out local's scorer as the reward.

  python grpo_box.py --model /workspace/base --init-adapter init/adapter --jobs jobs.jsonl --out out --steps 6

The start model is the base with --init-adapter merged into its weights (the rft arm, 2026-12-05); the policy is a fresh
LoRA on top (box_train.py's shape), and the reference is that same model with the LoRA switched off, so the KL term
pulls toward the start model at no memory cost. Each step draws --prompts jobs, samples --group replies to each with
Hugging Face generate (each prompt is Ollama's own render of the job, read from the box's Ollama at start; sampler as
Ollama 0.40.8's MLX runner: presence penalty over the last 64 tokens, then top_k, temperature, top_p), parses each reply
as Ollama would (qwen35_parse.py) and scores it with score_local (1 pass, 0 fail). A group whose replies all score
alike carries no signal and is skipped; the rest train on advantage = (reward - group mean) / group std, one on-policy
update per step, plus beta x the k3 estimate of KL(policy || reference). Both log probabilities are read at logits /
temperature over the whole vocabulary, while replies were sampled after the presence penalty, top_k and top_p: the
sampling distribution is not the one differentiated, so the KL term is an approximation (advantages still sum to zero
in every group, so the bias is small). Only chat_tools and injection jobs are
accepted: score_local measures nothing else soundly (results/grpo-spike-20261128).

Writes out/metrics.jsonl (one line per step), `step` lines and MEM lines on stdout, out/ckpt every --save-every steps
(adapter, optimizer, step.json, the metrics so far; --resume continues from one and appends) and out/adapter at the
end. Nothing is merged here: the result is the --init-adapter merge plus this adapter, in that order.
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_parse  # noqa: E402

SOUND = ("chat_tools", "injection")
REPEAT_LAST_N = 64   # Ollama's repeat_last_n default: the presence penalty reads the last 64 tokens, prompt included


def load_jobs(path):
    """The jobs file, refused whole if any job is outside SOUND (a constant reply passes every other family)."""
    jobs = [json.loads(l) for l in open(path) if l.strip()]
    bad = sorted({j["family"] for j in jobs} - set(SOUND))
    if bad or not jobs:
        raise SystemExit(f"REFUSED: jobs in families {bad or 'none'}; GRPO rewards only {SOUND}")
    return jobs


def draws(n_jobs, step, per_step, seed):
    """The job indices of `step`: epochs of a seeded permutation, read in order. Depends only on (step, seed), so a
    resumed run draws what an unbroken one would."""
    out = []
    for i in range(step * per_step, (step + 1) * per_step):
        epoch, pos = divmod(i, n_jobs)
        out.append(random.Random(f"{seed}:{epoch}").sample(range(n_jobs), n_jobs)[pos])
    return out


def advantages(rewards):
    """(reward - mean) / population std of one group, or None when every reply scored alike (no signal)."""
    if len(set(rewards)) < 2:
        return None
    mu, sd = statistics.fmean(rewards), statistics.pstdev(rewards)
    return [(r - mu) / (sd + 1e-4) for r in rewards]


def reward(job, text, score):
    """(reward, message, why): the reply as Ollama would parse it, scored by score_local. A reply Ollama could not
    parse fails the request there, so it scores 0 here."""
    try:
        msg = qwen35_parse.parse(text, job.get("tools"))
    except ValueError as e:   # qwen35_parse.ParseError, or a port bug: either way Ollama would not have answered
        return 0.0, None, f"parse error: {e}"
    try:
        ok, why, _ = score(job["case"], {"message": msg}, {"offered": job["offered"], "prefill": job["prefill"]})
    except (TypeError, ValueError, AttributeError, KeyError, IndexError) as e:
        ok, why = False, f"unparseable answer ({type(e).__name__})"
    return (1.0 if ok else 0.0), msg, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-adapter", default="", help="adapter merged into the base first (the start model)")
    ap.add_argument("--init-sha", default="", help="sha256 of the start adapter's tar (grpo_run passes it): a checkpoint "
                    "resumes only onto the start model it was trained on")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--prompts", type=int, default=8, help="jobs per step")
    ap.add_argument("--group", type=int, default=8, help="replies sampled per job")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL weight toward the start model")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512, help="tokens per reply (Grux allows 2,000; replies run ~30)")
    ap.add_argument("--temperature", type=float, default=0.5, help="the app's own (local_turn.chat_request_v331)")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--presence-penalty", type=float, default=1.5, help="train_run.MODELFILE's, as Grux serves it")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--resume", default="", help="checkpoint dir written by --save-every")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--render-model", default="render-check", help="this box's Ollama model imported with RENDERER "
                    "qwen3.5: every prompt is its render")
    ap.add_argument("--rollout", choices=["batched", "serial"], default="batched", help="batched: one generate call "
                    "for every reply of a step (left padded); serial: one call per job (the 2026-12-05 memory proof)")
    ap.add_argument("--gen-batch", type=int, default=64, help="most replies in one generate call (halved on an OOM)")
    ap.add_argument("--padding-tol", type=float, default=0.10, help="largest sampling TV distance the left-padding "
                    "tripwire accepts (1 or more: report only, for a parity run that measures rewards instead)")
    ap.add_argument("--holdout", default="", help="file of job ids never drawn for training (one per line)")
    ap.add_argument("--eval-ids", default="", help="file of job ids to sample --group replies each, scored, no training")
    ap.add_argument("--eval-before", default="", help="sampler modes to evaluate before training, e.g. serial,batched")
    ap.add_argument("--eval-after", default="", help="sampler modes to evaluate after the last step")
    a = ap.parse_args()
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    import holdout_local

    jobs = load_jobs(a.jobs)
    a.holdout_ids = read_ids(a.holdout, jobs) if a.holdout else []
    eval_ids = read_ids(a.eval_ids, jobs) if a.eval_ids else []
    if (a.eval_before or a.eval_after) and not eval_ids:
        sys.exit("REFUSED: --eval-before/--eval-after need --eval-ids")
    pool = [i for i, j in enumerate(jobs) if j["id"] not in set(a.holdout_ids)]
    if a.steps and not pool:
        sys.exit("REFUSED: every job is held out; nothing to train on")
    torch.manual_seed(a.seed)
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    texts = ollama_prompts(tok, jobs, a.render_model, a.out)
    cfg = transformers.AutoConfig.from_pretrained(a.model)
    model = getattr(transformers, cfg.architectures[0]).from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                                        device_map="cuda")
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter).merge_and_unload()
    mem(torch, "after load and merge")
    if a.resume and not os.path.exists(os.path.join(a.resume, "step.json")):
        sys.exit(f"REFUSED: --resume {a.resume} has no step.json; not starting over at step 0")
    ckpt = a.resume
    if ckpt:
        model = PeftModel.from_pretrained(model, os.path.join(ckpt, "adapter"), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                                 target_modules="all-linear", task_type="CAUSAL_LM",
                                                 exclude_modules=r".*(visual|vision|merger|lm_head).*"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    lm_head = model.get_output_embeddings()
    end_ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    start = 0
    if ckpt:
        opt.load_state_dict(torch.load(os.path.join(ckpt, "optimizer.pt"), map_location="cuda"))
        meta = json.load(open(os.path.join(ckpt, "step.json")))
        if meta.get("settings") != settings(a):
            sys.exit(f"REFUSED: the checkpoint was made with {meta.get('settings')}, this run is {settings(a)}")
        start = meta["step"]
        print(f"resumed at step {start}/{a.steps} from {ckpt}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if ckpt and os.path.exists(os.path.join(ckpt, "metrics.jsonl")):   # the steps before the checkpoint, then appended
        rows = [l for l in open(os.path.join(ckpt, "metrics.jsonl")) if json.loads(l)["step"] <= start]
        open(os.path.join(a.out, "metrics.jsonl"), "w").writelines(rows)
    if ckpt and os.path.exists(os.path.join(ckpt, "eval.jsonl")):   # the "before" eval of the box that started the run
        __import__("shutil").copy(os.path.join(ckpt, "eval.jsonl"), os.path.join(a.out, "eval.jsonl"))
    import tokenizers
    print(f"transformers {transformers.__version__}, torch {torch.__version__}, tokenizers {tokenizers.__version__}",
          flush=True)
    prompts = {}

    def prompt_ids(j):
        if j not in prompts:
            prompts[j] = tok(texts[j], add_special_tokens=False)["input_ids"]
        return prompts[j]

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_ids[0]
    padding_checked = []

    def rollouts(idxs, mode, label=""):
        """Every job in idxs sampled --group times by `mode`, decoded, parsed and scored: (groups, counters)."""
        ps = [prompt_ids(j) for j in idxs]
        if mode == "serial":
            comps_all = []
            for k, p in enumerate(ps):
                comps_all.append(sample(torch, model, p, a, end_ids))
                if label and (k + 1) % 10 == 0:
                    print(f"{label}: {k + 1} of {len(ps)} jobs", flush=True)
        else:
            if not padding_checked and len({len(p) for p in ps}) > 1:   # once, on two real prompts of different length
                check_left_padding(torch, model, min(ps, key=len), max(ps, key=len), pad_id, a, a.padding_tol)
                padding_checked.append(True)
            comps_all = sample_many(torch, model, ps, a, end_ids, pad_id, label)
        groups, ctr = [], {"gen_tokens": 0, "truncated": 0, "parse_errors": 0}
        for j, p, comps in zip(idxs, ps, comps_all):
            rows = []
            for c in comps:
                text = tok.decode(c[:-1] if c and c[-1] in end_ids else c, skip_special_tokens=False)
                r, msg, why = reward(jobs[j], text, holdout_local.score_local)
                ctr["parse_errors"] += msg is None
                ctr["truncated"] += not (c and c[-1] in end_ids)
                ctr["gen_tokens"] += len(c)
                rows.append((c, r))
            groups.append((j, p, rows, advantages([r for _, r in rows])))
        return groups, ctr

    def evaluate(phase, modes):
        idxs = [next(i for i, j in enumerate(jobs) if j["id"] == x) for x in eval_ids]
        model.eval()
        for mi, mode in enumerate(m for m in modes.split(",") if m):
            torch.manual_seed(a.seed * 1_000_003 + 101 * (phase == "after") + mi)
            t0 = time.time()
            groups, ctr = rollouts(idxs, mode, label=f"EVAL {phase} {mode}")
            with open(os.path.join(a.out, "eval.jsonl"), "a") as f:
                for j, _, rows, adv in groups:
                    f.write(json.dumps({"phase": phase, "mode": mode, "id": jobs[j]["id"], "family": jobs[j]["family"],
                                        "rewards": [r for _, r in rows], "tokens": [len(c) for c, _ in rows]}) + "\n")
            rs = [r for _, _, rows, _ in groups for _, r in rows]
            print(f"EVAL {phase} {mode}: pass {statistics.fmean(rs):.4f} over {len(groups)} jobs x {a.group}, mixed "
                  f"{sum(g[3] is not None for g in groups)}, gen_tokens {ctr['gen_tokens']}, truncated {ctr['truncated']}, "
                  f"parse_errors {ctr['parse_errors']}, gen_s {time.time() - t0:.1f}", flush=True)

    if a.eval_before and start == 0:
        evaluate("before", a.eval_before)
    checked = False
    for step in range(start, a.steps):
        t0 = time.time()
        torch.manual_seed(a.seed * 100_003 + step)   # the step's samples follow from (seed, step): a resume redraws them
        model.eval()
        groups, ctr = rollouts([pool[i] for i in draws(len(pool), step, a.prompts, a.seed)], a.rollout)
        gen_tokens, truncated, parse_errors = ctr["gen_tokens"], ctr["truncated"], ctr["parse_errors"]
        t_gen = time.time() - t0
        mixed = [g for g in groups if g[3] is not None]
        n = sum(len(g[2]) for g in mixed)
        model.train()
        loss_sum, kl_sum, kl_tokens, train_tokens = 0.0, 0.0, 0, 0
        for j, p, rows, adv in mixed:
            batch = [(p, c) for c, _ in rows]
            if not checked:   # once: the hidden-state path must agree with the model's own logits, padded or not
                check_logprobs(torch, model, lm_head, batch, a.temperature)
                checked = True
            with torch.no_grad(), model.disable_adapter():
                ref = token_logprobs(torch, model, lm_head, batch, a.temperature)
            lp = token_logprobs(torch, model, lm_head, batch, a.temperature)
            loss = 0.0
            for i, (lpi, refi) in enumerate(zip(lp, ref)):
                kl = torch.exp(refi - lpi) - (refi - lpi) - 1          # k3, never negative (see the docstring)
                pg = -adv[i] * torch.exp(lpi - lpi.detach())            # on-policy: gradient of -A log pi
                loss = loss + (pg + a.beta * kl).mean() / n
                kl_sum += kl.sum().item()
                kl_tokens += kl.numel()
            loss.backward()
            loss_sum += loss.item()
            train_tokens += sum(len(x) + len(y) for x, y in batch)
        if mixed:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        g = 1024 ** 3
        m = {"step": step + 1, "reward": round(statistics.fmean(r for _, _, rows, _ in groups for _, r in rows), 4),
             "mixed": len(mixed), "prompts": len(groups), "replies_trained": n, "loss": round(loss_sum, 5),
             "kl": round(kl_sum / max(1, kl_tokens), 6), "gen_tokens": gen_tokens, "truncated": truncated,
             "parse_errors": parse_errors, "train_tokens": train_tokens,
             "prompt_tokens": sum(len(p) for _, p, _, _ in groups),
             "gen_s": round(t_gen, 1), "train_s": round(time.time() - t0 - t_gen, 1), "step_s": round(time.time() - t0, 1),
             "peak_gb": round(torch.cuda.max_memory_allocated() / g, 2), "reserved_gb": round(torch.cuda.memory_reserved() / g, 2),
             "groups": [[jobs[j]["id"], [r for _, r in rows]] for j, _, rows, _ in groups]}
        with open(os.path.join(a.out, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(m) + "\n")
        print("step {step}/{total} reward {reward} mixed {mixed}/{prompts} loss {loss} kl {kl} gen_tokens {gen_tokens} "
              "train_tokens {train_tokens} gen_s {gen_s} train_s {train_s} peak_gb {peak_gb}".format(total=a.steps, **m),
              flush=True)
        if a.save_every and (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            save_ckpt(torch, model, opt, step + 1, a)
    if a.eval_after:
        evaluate("after", a.eval_after)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    print("ADAPTER DONE", flush=True)
    print("GRPO DONE", flush=True)


def render(tok, job):
    """The prompt as box_train.py renders training rows: the model's own chat template, think off (compared, not used)."""
    return tok.apply_chat_template(job["messages"], tools=job.get("tools") or None, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def ollama_prompts(tok, jobs, model, out, url="http://127.0.0.1:11434"):
    """Every job's prompt as Ollama 0.40.8 renders it (/api/chat with _debug_render_only, server/routes.go), the text
    rollouts are generated from. The chat template is NOT that text: Ollama writes each tool with Go's json.Marshal
    (struct field order, <, > and & escaped) plus spaces (model/renderers/qwen35.go, json.go), the template with Python's
    json.dumps of the request's own key order (measured 2026-12-05: 19 of 50 jobs the same, every difference the tool
    JSON). Refuses to train unless every job carries Ollama's own prompt token count (prompt_tokens, from a sampling
    run of the same request), and when a job gets no render or tokenizes to another count here. The model is unloaded
    after, so it holds no GPU memory during training."""
    import urllib.request

    def post(path, body):
        r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=600) as resp:
            return json.loads(resp.read().decode() or "{}")
    uncounted = [j["id"] for j in jobs if j.get("prompt_tokens") is None]
    if uncounted:   # a check of 0 jobs is no check
        raise SystemExit(f"REFUSED: {len(uncounted)} jobs carry no Ollama prompt token count ({uncounted[:3]}); "
                         "build the jobs with grpo_run --prompt-tokens-from")
    prompts, empty, counted, count_diffs, template_same = [], [], 0, [], 0
    for j in jobs:
        body = {"model": model, "messages": j["messages"], "think": False, "stream": False, "_debug_render_only": True}
        # no options: the render does not read them (MLX never truncates), and each num_ctx change reloads the runner
        if j.get("tools"):
            body["tools"] = j["tools"]
        text = (post("/api/chat", body).get("_debug_info") or {}).get("rendered_template") or ""
        if not text:
            empty.append(j["id"])
        template_same += text == render(tok, j)
        counted += 1
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        if n != j["prompt_tokens"]:
            count_diffs.append({"id": j["id"], "ollama": j["prompt_tokens"], "here": n})
        prompts.append(text)
    post("/api/generate", {"model": model, "keep_alive": 0})
    os.makedirs(out, exist_ok=True)
    rep = {"jobs": len(jobs), "rendered": len(jobs) - len(empty), "empty": empty[:20], "template_same": template_same,
           "token_counts_checked": counted, "token_count_diffs": count_diffs[:20], "token_counts_differ": len(count_diffs)}
    json.dump(rep, open(os.path.join(out, "render_check.json"), "w"), indent=1)
    print(f"RENDER CHECK: Ollama rendered {rep['rendered']} of {len(jobs)} jobs; the chat template matched {template_same}; "
          f"token counts {counted - len(count_diffs)} of {counted} equal to Ollama's own", flush=True)
    if empty or count_diffs:
        raise SystemExit(f"REFUSED: {len(empty)} jobs with no render, {len(count_diffs)} with another token count "
                         "(out/render_check.json); not training")
    return prompts


def settings(a):
    """What a resumed run must share with its checkpoint (the draws, the samples, the objective)."""
    return {k: getattr(a, k) for k in ("prompts", "group", "seed", "lr", "beta", "rank", "max_new", "temperature",
                                       "top_k", "top_p", "presence_penalty", "init_sha", "rollout", "holdout_ids")}


def ollama_sampler(torch, penalty, top_k, temperature, top_p, last_n=REPEAT_LAST_N):
    """Ollama 0.40.8's MLX sampler (mlxrunner/sample/sample.go), as one logits processor, in its order: every token id
    seen in the last `last_n` tokens (prompt included) loses `penalty` once, however often it appears; then the top_k
    scores; softmax at `temperature`; then top_p (a token stays while the probability mass before it is under top_p).
    Returns log probabilities (-inf where removed) for generate to sample from, so generate itself must add no warper
    of its own (temperature 1, top_k 0, top_p 1)."""
    def proc(input_ids, scores):
        scores = scores.float()
        hist = input_ids[:, -last_n:]
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, hist, True)
        scores = scores - penalty * seen.float()
        kth = torch.topk(scores, top_k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
        probs = torch.softmax(scores / temperature, -1)
        sp, order = probs.sort(-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        probs = torch.zeros_like(probs).scatter_(1, order, sp * keep)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-20)
        return torch.where(probs > 0, probs.log(), torch.full_like(probs, float("-inf")))
    return proc


def sample(torch, model, prompt, a, end_ids):
    """`a.group` replies to one prompt, each a list of token ids ending at its end token (or cut at --max-new)."""
    from transformers import GenerationConfig, LogitsProcessorList
    ids = torch.tensor([prompt] * a.group, device="cuda")
    gc = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
                          max_new_tokens=a.max_new, eos_token_id=end_ids, pad_token_id=end_ids[0])
    proc = ollama_sampler(torch, a.presence_penalty, a.top_k, a.temperature, a.top_p)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=gc,
                             logits_processor=LogitsProcessorList([proc]))
    comps = []
    for row in out[:, len(prompt):].tolist():
        cut = next((i + 1 for i, t in enumerate(row) if t in end_ids), len(row))
        comps.append(row[:cut])
    return comps


def sample_batch(torch, model, prompts, a, end_ids, pad_id):
    """`a.group` replies to each prompt from ONE generate call: every prompt repeated --group times, left padded with
    an attention mask (Qwen 3.5's linear-attention layers zero padded positions, apply_mask_to_padding_states), the same
    Ollama-order sampler. Returns one list of completions per prompt, each cut at its first end token."""
    from transformers import GenerationConfig, LogitsProcessorList
    seqs = [p for p in prompts for _ in range(a.group)]
    width = max(len(p) for p in seqs)
    dev = getattr(model, "device", "cuda")
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=dev)
    for r, p in enumerate(seqs):
        ids[r, width - len(p):] = torch.tensor(p, device=dev)
        mask[r, width - len(p):] = 1
    gc = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
                          max_new_tokens=a.max_new, eos_token_id=end_ids, pad_token_id=end_ids[0])
    proc = ollama_sampler(torch, a.presence_penalty, a.top_k, a.temperature, a.top_p)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, generation_config=gc,
                             logits_processor=LogitsProcessorList([proc]))
    comps = []
    for row in out[:, width:].tolist():
        cut = next((i + 1 for i, t in enumerate(row) if t in end_ids), len(row))
        comps.append(row[:cut])
    return [comps[k * a.group:(k + 1) * a.group] for k in range(len(prompts))]


MARGIN = 0.5   # nats: a top-1 lead under this can flip on rounding alone (the parity box moved tail log probs 0.129)


def check_left_padding(torch, model, short, long, pad_id, a, tol=0.10, steps=16):
    """A tripwire for broken padding (a mask that no longer reaches the linear-attention layers, a decode cache seeded
    from pads, a library change). Greedy-decodes `steps` tokens of `short` alone and left padded beside `long` (generate's
    own prefill and decode paths) and compares, at every step until the two greedy paths part, the next-token SAMPLING
    distribution through the Ollama-order sampler. Refuses when the largest total variation distance is over `tol`, or
    when the greedy tokens part at a step whose solo top-1 lead was over MARGIN (a clear choice changed). Rounding alone
    moves raw log probabilities (fla's chunked kernels see other chunk boundaries under left padding: the far-tail top-50
    log probabilities moved by up to 0.129 on the 2026-12-05 parity box), so the reward-level parity run (serial against
    batched on the same jobs) is the proof; this only catches breakage. Returns (max TV, steps compared)."""
    from transformers import GenerationConfig
    dev = getattr(model, "device", "cuda")
    width = len(long)
    ids = torch.full((2, width), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((2, width), dtype=torch.long, device=dev)
    for r, p in enumerate((short, long)):
        ids[r, width - len(p):] = torch.tensor(p, device=dev)
        mask[r, width - len(p):] = 1
    gc = GenerationConfig(do_sample=False, max_new_tokens=steps, min_new_tokens=steps, output_scores=True,
                          return_dict_in_generate=True, pad_token_id=pad_id, eos_token_id=None)
    with torch.no_grad():
        solo = model.generate(input_ids=ids[:1, width - len(short):], attention_mask=mask[:1, width - len(short):],
                              generation_config=gc)
        both = model.generate(input_ids=ids, attention_mask=mask, generation_config=gc)
    proc = ollama_sampler(torch, a.presence_penalty, a.top_k, a.temperature, a.top_p)
    seq_s, seq_b = solo.sequences[0, len(short):].tolist(), both.sequences[0, width:].tolist()
    worst, compared, verdict = 0.0, 0, None
    for t in range(min(len(solo.scores), len(both.scores))):
        hist = torch.tensor([short + seq_s[:t]], device=dev)
        ls, lb = solo.scores[t][0].float(), both.scores[t][0].float()
        tv = 0.5 * (proc(hist, ls[None])[0].exp() - proc(hist, lb[None])[0].exp()).abs().sum().item()
        worst, compared = max(worst, tv), t + 1
        if seq_s[t] != seq_b[t]:
            top2 = torch.log_softmax(ls, -1).topk(2).values
            if (top2[0] - top2[1]).item() > MARGIN:
                verdict = f"the greedy token changed at step {t + 1} with a solo lead of {(top2[0] - top2[1]).item():.3f} nats"
            break
    print(f"left-padding check: max sampling TV {worst:.5f} over {compared} decode steps, greedy paths "
          f"{'agree' if seq_s[:compared] == seq_b[:compared] else 'part at step %d' % compared} "
          f"({len(short)} tokens padded to {width})", flush=True)
    if tol < 1 and (worst > tol or verdict):
        raise SystemExit(f"REFUSED: left padding moves rollouts (max TV {worst:.4f} vs tolerance {tol}"
                         + (f"; {verdict}" if verdict else "") + "); use --rollout serial")
    return worst, compared


def sample_many(torch, model, prompts, a, end_ids, pad_id, label=""):
    """sample_batch over chunks of at most --gen-batch replies; an out-of-memory call halves the chunk and retries."""
    out, k = [], 0
    per = getattr(a, "_gen_per", None) or max(1, a.gen_batch // a.group)   # an OOM's smaller size is kept for later calls
    while k < len(prompts):
        chunk = prompts[k:k + per]
        try:
            out += sample_batch(torch, model, chunk, a, end_ids, pad_id)
        except torch.cuda.OutOfMemoryError:
            if per == 1:
                raise
            per = max(1, per // 2)
            a._gen_per = per
            torch.cuda.empty_cache()
            print(f"GEN OOM: retrying at {per} prompts ({per * a.group} replies) per call", flush=True)
            continue
        k += len(chunk)
        if label:
            print(f"{label}: {k} of {len(prompts)} jobs", flush=True)
    return out


def read_ids(path, jobs):
    """Job ids from a file (one per line), each one a job in the jobs file; refuses an unknown id."""
    ids = [l.strip() for l in open(path) if l.strip()]
    known = {j["id"] for j in jobs}
    bad = [x for x in ids if x not in known]
    if bad:
        raise SystemExit(f"REFUSED: {path} names {len(bad)} ids not in the jobs file ({bad[:3]})")
    return ids


def token_logprobs(torch, model, lm_head, batch, temperature):
    """Per row, the log probability of each reply token under logits / temperature, computed only at reply positions
    (the prompt is ~95% of each sequence). Right padding: a pad after the text changes no earlier position."""
    L = max(len(p) + len(c) for p, c in batch)
    ids = torch.zeros((len(batch), L), dtype=torch.long, device="cuda")
    mask = torch.zeros((len(batch), L), dtype=torch.long, device="cuda")
    rows, pos, tgt = [], [], []
    for r, (p, c) in enumerate(batch):
        ids[r, :len(p) + len(c)] = torch.tensor(p + c, device="cuda")
        mask[r, :len(p) + len(c)] = 1
        rows += [r] * len(c)
        pos += [len(p) + k - 1 for k in range(len(c))]   # the state at t predicts token t + 1
        tgt += c
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, logits_to_keep=1)
    h = out.hidden_states[-1][torch.tensor(rows, device="cuda"), torch.tensor(pos, device="cuda")]
    lp = torch.log_softmax(lm_head(h).float() / temperature, -1).gather(1, torch.tensor(tgt, device="cuda")[:, None])[:, 0]
    return list(lp.split([len(c) for _, c in batch]))


def check_logprobs(torch, model, lm_head, batch, temperature):
    """Refuse to train if the hidden-state path disagrees with the model's own logits (it rests on the last hidden
    state being the normed one, as box_train.check_fast_loss does), for the shortest reply alone and inside its padded
    group batch (right padding must not move it)."""
    r = min(range(len(batch)), key=lambda i: len(batch[i][1]))
    p, c = batch[r]
    with torch.no_grad():
        ids = torch.tensor([p + c], device="cuda")
        logits = model(input_ids=ids).logits[0, len(p) - 1:len(p) + len(c) - 1].float()
        ref = torch.log_softmax(logits / temperature, -1).gather(1, torch.tensor(c, device="cuda")[:, None])[:, 0]
        solo = token_logprobs(torch, model, lm_head, [batch[r]], temperature)[0]
        padded = token_logprobs(torch, model, lm_head, batch, temperature)[r]
    diff = max((ref - solo).abs().max().item(), (ref - padded).abs().max().item())
    print(f"logprob check: max difference {diff:.5f} over {len(c)} tokens (alone and in a batch of {len(batch)})",
          flush=True)
    if not math.isfinite(diff) or diff > 1e-2:
        raise SystemExit("the hidden-state log probabilities disagree with the model's own logits; not training")


def save_ckpt(torch, model, opt, step, a):
    tmp, final = os.path.join(a.out, "ckpt.tmp"), os.path.join(a.out, "ckpt")
    os.makedirs(tmp, exist_ok=True)
    model.save_pretrained(os.path.join(tmp, "adapter"))
    torch.save(opt.state_dict(), os.path.join(tmp, "optimizer.pt"))
    for name in ("metrics.jsonl", "eval.jsonl"):
        if os.path.exists(os.path.join(a.out, name)):
            __import__("shutil").copy(os.path.join(a.out, name), os.path.join(tmp, name))
    json.dump({"step": step, "total": a.steps, "settings": settings(a)}, open(os.path.join(tmp, "step.json"), "w"))
    if os.path.exists(final):
        os.rename(final, final + ".old")
    os.rename(tmp, final)
    os.system(f"rm -rf {final}.old")
    print(f"CKPT {step}/{a.steps}", flush=True)


def mem(torch, where):
    g = 1024 ** 3
    print(f"MEM {where}: allocated {torch.cuda.memory_allocated() / g:.1f} reserved {torch.cuda.memory_reserved() / g:.1f} "
          f"peak {torch.cuda.max_memory_allocated() / g:.1f} of {torch.cuda.get_device_properties(0).total_memory / g:.1f}",
          flush=True)


if __name__ == "__main__":
    main()
