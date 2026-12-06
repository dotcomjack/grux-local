#!/usr/bin/env python3
"""GGUF builds of trained Grux Local tiers, scored against their nvfp4 (MLX runtime) builds on the same sets.

Per tier, on a leased spot box (several tiers share one box, one after another): upload the trained adapter, download
the public base from Hugging Face, merge (s2/gguf_box.py, box_train's own merge and finalize), convert the merged
model with llama.cpp's convert_hf_to_gguf.py at LLAMA_CPP_TAG, quantize (Q4_K_M by default, --quant per tier), and
import it into the box's Ollama with the Modelfile of Ollama's library qwen3.5 GGUF of the same size, read from the
registry (renderer, parser, template and parameters, never typed here). Then, before any full scoring:

  kill rule: one Grux turn must come back as a tool call, and a limited held-out v3 pass (--kill-jobs per family)
  must score within --kill-points of the MLX build on the same jobs. A tier that fails stops there with the reason in
  gguf-status.json; a template or parser mismatch costs minutes, not a full scoring run.

A tier that passes is scored with train_run.score_model on held-out v3, v1, v2 and S1, --passes times, think false
(as Grux sends it). Rows go in the tier's run dir as eval-gguf-<tag>-<set>[-pass<k>].jsonl, never an MLX row's name.
The box that holds the small tiers also scores the shipped registry tags on v1, v2 and S1 (digest checked), rows in
--shipped-run. Every box is reserved and settled through the spend meter (GRUX_SWING_CHARTER names the charter).

  DAYTONA_API_KEY=<your key> GRUX_SWING_CHARTER=<charter> python s2/gguf_run.py --run results/gguf-<stamp> \\
    --train-root results/train-v3-20261116 --meter <meter cli> [--preflight-only]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import holdout_v3  # noqa: E402
import lease  # noqa: E402
import suite  # noqa: E402
import train_run  # noqa: E402  (sets suite.THINK = False: Grux sends think false on every call)
from eval_run import BOX_EXTRA, PRICE, log, manifest_url, probe  # noqa: E402
from train_box import BOOT, OLLAMA_VERSION, TrainBox  # noqa: E402

# Ollama 0.40.8 builds its llama.cpp runner from this exact tag (LLAMA_CPP_VERSION in its source at v0.40.8), and the
# tag's converter registers Qwen3_5ForConditionalGeneration (qwen35) and Qwen3_5MoeForConditionalGeneration
# (qwen35moe): the GGUF is written by the same llama.cpp that loads it.
LLAMA_CPP_TAG = "b11738"
LLAMA_CPP_COMMIT = "f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb"
TIERS = {"2b": ("Qwen/Qwen3.5-2B", "qwen3.5:2b"), "4b": ("Qwen/Qwen3.5-4B", "qwen3.5:4b"),
         "9b": ("Qwen/Qwen3.5-9B", "qwen3.5:9b"), "pro": ("Qwen/Qwen3.5-35B-A3B", "qwen3.5:35b-a3b")}
# Host RAM and disk (GB) a tier's build needs, checked on the box before its base is downloaded. A 35B merges on the
# host when the card cannot hold its 70 GB of bf16 (an RTX 5090): about 80 GB of RAM, and base, merged and bf16 GGUF
# side by side at the peak.
HOST_NEEDS = {"2b": (16, 60), "4b": (24, 80), "9b": (40, 120), "pro": (80, 250)}
# The 2B tag points at the r5 pilot's GGUF at num_batch 256 since 2026-11-27 (README, results/v1.json); 601cd23c66ef was
# the first 2B, and preflight refused every shipped run against it from then on. The 4B tag points at the round 5 4B
# (seed 7) since 2026-12-03; 1de6472396f2 was the first 4B.
SHIPPED = {"2b": "86255f201bd6", "4b": "5482e054b1c8", "9b": "357e4bd45ff0"}
SHIPPED_TAG = "gruxai.com/grux/grux-local:{}"
SHIPPED_SETS = ("holdout", "holdout_v2", "s1", "local")   # their v3 is scored on its own (eval_run --set holdout_v3)
COMPARED_SETS = ("holdout_v3", "holdout", "holdout_v2", "s1")   # the sets a GGUF tier is compared with its MLX build on
# (train_run.SETS also scores held-out v4, which the MLX rows of tiers trained before it do not have)
# Scored on every GGUF tier: the compared sets, then held-out local, the Mac app's own chat turn at the tier's Mac window
# (train_run.local_set). Scored on the box, so no GGUF has to come to this machine to be judged (2026-12-01: 4 of 5
# overnight GGUFs were refused a download for disk, and one that landed was read 5 minutes early and dropped).
GGUF_SETS = COMPARED_SETS + ("local",)
# daytona 0.231.1's GpuType values (read 2026-11-17); preflight uses the SDK's own enum when it is installed.
GPU_TYPES_SDK = "0.231.1"
GPU_TYPES = ("H100", "H200", "B200", "B300", "L40S", "RTX-PRO-6000", "RTX-4090", "RTX-5090", "MI355X")
# A tier in one of these is not built again by a rerun. "damaged" (the model failed job after job on a live box,
# train_run.SetDamaged) and "refused" (the box was too small) are not final: a rerun tries again.
FINAL = ("scored", "killed", "stopped")
TEARDOWN_HOURS = 0.05   # about 3 minutes of delete and in-flight work kept out of the cap (eval_run.TEARDOWN_USD)
MIN_BOX_HOURS = 0.25    # no box is bought for less than this (eval_run.MIN_BOX_HOURS): setup alone takes minutes
CPU_HOUR, GB_HOUR = 0.0504, 0.0162   # what a GPU box bills beside the GPU (eval_run.BOX_EXTRA at 16 vCPU, 192 GB)
GGUF_SETUP = (
    "apt-get install -y -qq build-essential >/dev/null 2>&1; "
    # Never llama.cpp's requirements file: it pins torch from the CPU index, and a replaced torch stops transformers
    # importing (train_box BOOT, measured 2026-10-22). The converter reads gguf-py from its own tree.
    "pip install -q --break-system-packages cmake pyyaml tqdm requests >/dev/null 2>&1 && "
    f"curl -fsSL -o /tmp/llama.tar.gz https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.tar.gz && "
    "rm -rf /workspace/llama.cpp && mkdir -p /workspace/llama.cpp && "
    "tar xzf /tmp/llama.tar.gz -C /workspace/llama.cpp --strip-components=1 && rm -f /tmp/llama.tar.gz && "
    "cd /workspace/llama.cpp && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
    "-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF >/workspace/llama-build.log 2>&1 && "
    "cmake --build build --target llama-quantize -j $(nproc) >>/workspace/llama-build.log 2>&1 && "
    "test -x build/bin/llama-quantize && python convert_hf_to_gguf.py --help >/dev/null && "
    "python -c 'import torch; assert torch.__version__.startswith(\"2.11.\"), torch.__version__; "
    "print(\"llama.cpp ready, torch\", torch.__version__)'")
LOCK = threading.Lock()
RESERVE_LOCK = threading.Lock()   # one meter call at a time: two box groups must not race on its ledger
STOP = threading.Event()          # set by main on Ctrl-C or a signal: no group buys another box or starts a tier


# --------------------------------------------------------------------------- pure parts (tested without a box)

def p95(xs):
    """Nearest-rank 95th percentile: the smallest value at or above 95% of the list."""
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)] if s else None


def rows(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def chat_p95(paths):
    """p95 of per-request seconds over S1's chat families (chat_tools, chat_plain, chat_honesty) in these row files.
    A skipped row counts at the seconds it took: leaving it out would hide the slowest requests."""
    xs = [r["s"] for p in paths for r in rows(p) if str(r.get("family", "")).startswith("chat_") and "s" in r]
    return {"p95_s": p95(xs), "n": len(xs)}


def rate(gpu, cpu=None, memory=None):
    """Dollars an hour: the GPU's rate plus the box's vCPU and RAM at what they bill (H200, 16 vCPU, 192 GB: $6.5268,
    the rate Daytona charged in the 2026-11-15 smoke run). Without the box's own numbers, eval_run.BOX_EXTRA."""
    extra = cpu * CPU_HOUR + memory * GB_HOUR if cpu and memory else BOX_EXTRA
    return PRICE.get(gpu, max(PRICE.values())) + extra


def gpu_name(info):
    g = str(info.get("gpu_type")).split(".")[-1].replace("_", "-").strip("'>")
    return next((k for k in PRICE if k.replace("-", "") == g.replace("-", "").upper()), g)


def gguf_model(mlx_tag):
    """The Ollama name of a tier's GGUF build, and so the label of its rows: eval-gguf-<tag>-... never matches an MLX
    row (eval-grux-...), a base row (eval-base-...) or sweep_report's eval-grux-* glob."""
    return "gguf-" + mlx_tag


def library_modelfile(config, params, template, gguf_path):
    """The Modelfile of Ollama's library GGUF of the same size, pointed at our file. Refuses (ValueError) a library
    config without a renderer or a parser: Grux's tool calls are read by the qwen3.5 parser, and without one every
    call would arrive as plain text."""
    if config.get("model_format") != "gguf":
        raise ValueError(f"library model is {config.get('model_format')}, not gguf")
    for k in ("renderer", "parser"):
        if not config.get(k):
            raise ValueError(f"library config has no {k}")
    lines = [f"FROM {gguf_path}"]
    if template:
        lines.append(f'TEMPLATE """{template}"""')
    lines += [f"RENDERER {config['renderer']}", f"PARSER {config['parser']}"]
    for k, v in params.items():
        for x in (v if isinstance(v, list) else [v]):
            lines.append(f"PARAMETER {k} {json.dumps(x) if isinstance(x, str) else x}")
    return "\n".join(lines) + "\n"


def kill_verdict(gguf_rows, mlx_paths, max_points):
    """(kill, why, gguf %, mlx %). The MLX side is the same jobs in every MLX pass file there is (their mean); a job
    with no MLX row refuses the comparison instead of guessing (kill, so the tier never scores unchecked)."""
    ids = [r["case"] for r in gguf_rows]
    if not ids:
        return True, "the limited pass wrote no rows", None, None
    by_pass = [{r["case"]: bool(r.get("pass")) for r in rows(p)} for p in mlx_paths]
    by_pass = [m for m in by_pass if m]
    missing = [i for i in ids if not by_pass or any(i not in m for m in by_pass)]
    if missing:
        return True, f"no MLX row to compare for {len(missing)} jobs (first {missing[0]})", None, None
    g = 100.0 * sum(bool(r.get("pass")) for r in gguf_rows) / len(ids)
    m = 100.0 * sum(mp[i] for mp in by_pass for i in ids) / (len(ids) * len(by_pass))
    if m - g > max_points:
        return True, f"GGUF {g:.1f}% against MLX {m:.1f}% on the same {len(ids)} jobs, more than {max_points} points under", g, m
    return False, f"GGUF {g:.1f}% against MLX {m:.1f}% on the same {len(ids)} jobs", g, m


def limited_v3(per_family):
    """The first `per_family` held-out v3 jobs of each family, in bank order (deterministic)."""
    seen = {}
    return [c for c in holdout_v3.cases() if seen.setdefault(c["family"], []).append(1) or len(seen[c["family"]]) <= per_family]


def parse_host(out):
    """nproc, MemTotal bytes, cgroup memory.max, free and total bytes of /workspace (one per line) -> GB."""
    v = out.split()
    ram = int(v[1])
    if v[2].isdigit():
        ram = min(ram, int(v[2]))
    return {"nproc": int(v[0]), "ram_gb": round(ram / 1e9, 1), "disk_free_gb": round(int(v[3]) / 1e9, 1),
            "disk_gb": round(int(v[4]) / 1e9, 1)}


HOST_CMD = ("nproc; awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo; cat /sys/fs/cgroup/memory.max 2>/dev/null || "
            "echo max; df -B1 --output=avail /workspace | tail -1; df -B1 --output=size /workspace | tail -1")


def host_short(host, tier):
    need_ram, need_disk = HOST_NEEDS[tier]
    bad = []
    if host["ram_gb"] < need_ram:
        bad.append(f"{host['ram_gb']} GB RAM, needs {need_ram}")
    if host["disk_free_gb"] < need_disk:
        bad.append(f"{host['disk_free_gb']} GB free disk, needs {need_disk}")
    return "; ".join(bad) or None


def status(tier_dir):
    p = os.path.join(tier_dir, "gguf-status.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def set_status(tier_dir, stage, why, **extra):
    json.dump({"stage": stage, "why": why, **extra}, open(os.path.join(tier_dir, "gguf-status.json"), "w"), indent=1)


def update_manifest(tier_dir, **kv):
    p = os.path.join(tier_dir, "gguf-manifest.json")
    m = json.load(open(p)) if os.path.exists(p) else {}
    m.update(kv)
    json.dump(m, open(p, "w"), indent=1)
    return m


# --------------------------------------------------------------------------- preflight ($0, before any box)

def default_fetch(url, accept="application/vnd.docker.distribution.manifest.v2+json"):
    r = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "grux-local-eval/1"})
    with urllib.request.urlopen(r, timeout=30) as resp:
        return resp.read()


def blob_url(model, digest):
    return manifest_url(model).rsplit("/manifests/", 1)[0] + "/blobs/" + digest


def library_parts(lib_tag, fetch):
    """(config, params, template) of a library tag, read from the registry: the manifest, then its small blobs."""
    man = json.loads(fetch(manifest_url(lib_tag)))
    config = json.loads(fetch(blob_url(lib_tag, man["config"]["digest"])))
    layer = {l["mediaType"].rsplit(".", 1)[-1]: l["digest"] for l in man["layers"]}
    params = json.loads(fetch(blob_url(lib_tag, layer["params"]))) if "params" in layer else {}
    template = fetch(blob_url(lib_tag, layer["template"])).decode() if "template" in layer else ""
    return config, params, template


def registry_digest(tag, fetch):
    """The digest Ollama lists for a tag: sha256 of its manifest bytes (checked 2026-11-17 against the three
    shipped tags and the smoke run's qwen3.5:35b-a3b)."""
    return hashlib.sha256(fetch(manifest_url(tag))).hexdigest()


def preflight(a, fetch=default_fetch):
    """(problems, facts). Every check here is free; a box is created only when problems is empty."""
    bad, facts, lim = [], {"modelfile": {}, "library": {}}, None
    for tier in a.tiers:
        d = os.path.join(a.train_root, tier)
        if not os.path.exists(os.path.join(d, "adapter.tar")):
            bad.append(f"{tier}: no adapter.tar in {d}")
            continue
        try:
            man = json.load(open(os.path.join(d, "manifest.json")))
        except (OSError, ValueError) as e:
            bad.append(f"{tier}: manifest.json unreadable: {e}")
            continue
        if man.get("model") != TIERS[tier][0]:
            bad.append(f"{tier}: trained from {man.get('model')}, expected {TIERS[tier][0]}")
        missing = [os.path.basename(train_run.eval_path(d, man.get("tag", ""), name, k))
                   for name in COMPARED_SETS for k in range(1, a.passes + 1)
                   if not os.path.exists(train_run.eval_path(d, man.get("tag", ""), name, k))]
        if missing:
            bad.append(f"{tier}: {len(missing)} MLX row files missing to compare with (first {missing[0]})")
        lim = lim or [c["id"] for c in limited_v3(a.kill_jobs)]
        for k in range(1, a.passes + 1):
            p = train_run.eval_path(d, man.get("tag", ""), "holdout_v3", k)
            have = {r.get("case") for r in rows(p)}
            gap = [i for i in lim if i not in have] if os.path.exists(p) else []
            if gap:
                bad.append(f"{tier}: {os.path.basename(p)} has no row for {len(gap)} kill-rule jobs (first {gap[0]})")
        lib = TIERS[tier][1]
        try:
            config, params, template = library_parts(lib, fetch)
            facts["modelfile"][tier] = library_modelfile(config, params, template, "{gguf}")
            facts["library"][tier] = {"tag": lib, "file_type": config.get("file_type"), "family": config.get("model_family")}
            if config.get("file_type") != a.quant[tier]:
                facts.setdefault("notes", []).append(
                    f"{tier}: library {lib} is {config.get('file_type')}; this run quantizes to {a.quant[tier]}")
        except Exception as e:
            bad.append(f"{tier}: library Modelfile for {lib}: {type(e).__name__}: {str(e)[:160]}")
    bad += [f"sets: {x}" for x in train_run.preflight_sets(GGUF_SETS)]
    if getattr(a, "pull_host", ""):   # $0 now, before a box: an unreachable host after scoring loses the GGUF with it
        free, why = host_free(a.pull_host, a.pull_dir)
        floor = getattr(a, "pull_host_floor", train_run.DISK_FLOOR)
        need = sum(gguf_estimate(t, a.quant.get(t, "Q4_K_M")) for t in a.tiers if t in a.pull)
        if free is None:
            bad.append(f"--pull-host: {why}")
        elif free < need + floor:   # the pull would be skipped after the box scored: the GGUF would leave with the box
            bad.append(f"--pull-host: {a.pull_host}:{a.pull_dir} has {free / 1e9:.2f} GB free; the pulls need about "
                       f"{need / 1e9:.2f} GB plus its {floor / 1e9:g} GB floor")
        else:
            facts["pull_host_free_gb"] = round(free / 1e9, 2)
    if not a.meter or not os.path.exists(a.meter):
        bad.append(f"no spend meter CLI at {a.meter!r} (--meter)")
    charter = os.path.expanduser(os.environ.get("GRUX_SWING_CHARTER", ""))
    if not charter or not os.path.exists(charter):
        bad.append("GRUX_SWING_CHARTER is not set to a charter file: the meter refuses every GPU box without one")
    if not os.environ.get("DAYTONA_API_KEY"):
        bad.append("DAYTONA_API_KEY is not set")
    if a.shipped:
        for t, want in SHIPPED.items():
            tag = SHIPPED_TAG.format(t)
            try:
                got = registry_digest(tag, fetch)
                if not got.startswith(want):
                    bad.append(f"{tag}: registry digest {got[:12]} is not the shipped {want}")
            except Exception as e:
                bad.append(f"{tag}: digest unverified: {type(e).__name__}: {str(e)[:120]}")
    try:
        ref = json.loads(fetch(f"https://api.github.com/repos/ggml-org/llama.cpp/git/ref/tags/{LLAMA_CPP_TAG}",
                               accept="application/vnd.github+json"))
        if ref.get("object", {}).get("sha") != LLAMA_CPP_COMMIT:
            bad.append(f"llama.cpp {LLAMA_CPP_TAG} now points at {ref.get('object', {}).get('sha')}, pinned "
                       f"{LLAMA_CPP_COMMIT}")
    except Exception as e:
        bad.append(f"llama.cpp pin unverified: {type(e).__name__}: {str(e)[:120]}")
    for g in sorted(set(a.gpu_of.values())):
        if g not in PRICE:
            bad.append(f"GPU {g}: no listed rate in eval_run.PRICE")
        try:
            from daytona import GpuType
            read = GpuType(g).value   # daytona 0.231.1 maps an unknown name to unknown_default_open_api, no ValueError
            if read != g:
                bad.append(f"GPU {g}: not a Daytona GpuType (the SDK reads it as {read})")
        except ValueError:
            bad.append(f"GPU {g}: not a Daytona GpuType")
        except Exception:   # no SDK here (a test stub): the values the SDK listed when this was written
            if g not in GPU_TYPES:
                bad.append(f"GPU {g}: not one of the GpuType values of daytona {GPU_TYPES_SDK}")
    return bad, facts


# --------------------------------------------------------------------------- on a box

def tool_probe(client, model):
    """(ok, detail): one Grux turn (the first held-out v3 job whose first step is a call) must come back as a tool
    call. A renderer or parser mismatch shows here as plain text where a call should be."""
    case = next(c for c in holdout_v3.cases() if "call" in c["steps"][0])
    req = holdout_v3.request_v3(case, model, 0)
    for attempt in (1, 2):   # retried once, as score_model retries every request (a cold load or a proxy 502)
        try:
            raw = client.post(req["path"], req["body"], timeout=1800)
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(5)
    else:
        try:   # a box that is gone is not a verdict on the model: the next box probes again
            client.get("/api/tags", timeout=30)
        except Exception as e2:
            raise train_run.BoxGone(f"Ollama stopped answering during the tool-call probe: {type(e2).__name__}") from None
        return False, f"{case['id']}: error twice: {err}"
    m = raw.get("message") or {}
    names = [(x.get("function") or {}).get("name") for x in m.get("tool_calls") or []]
    if not any(names):
        return False, f"{case['id']}: no tool call; reply began {str(m.get('content') or '')[:120]!r}"
    return True, f"{case['id']}: called {names}"


def tally(rows_):
    """[passed, scored]: a not_sent row (held-out local: 3.3.1 answers it with no model) is outside the rate."""
    sent = [x for x in rows_ if x.get("status") != "not_sent"]
    return [sum(bool(x.get("pass")) for x in sent), len(sent)]


def evaluate(client, model, tier_dir, mlx_tag, a, tier=None):
    """The kill rule, then (if it passes) the full scoring. Returns the stage: "killed" and "damaged" are written to
    gguf-status.json here; "scored" is written by run_tier after the rest of the tier's work. BoxGone
    propagates (a new box reruns the tier); SetDamaged in the limited pass stops the tier (the model, not the box)."""
    ok, detail = tool_probe(client, model)
    log(f"{model}: tool-call probe {'ok' if ok else 'FAILED'}: {detail}", tier_dir)
    update_manifest(tier_dir, tool_probe={"ok": ok, "detail": detail})
    if not ok:
        set_status(tier_dir, "killed", "tool-call probe: " + detail)
        return "killed"
    lim = limited_v3(a.kill_jobs)
    label = model + "-limit"
    try:
        train_run.score_model(client, model, tier_dir, a.parallel, 1,
                              sets={"holdout_v3": (lambda: lim, None, None)}, label=label)
    except train_run.SetDamaged as e:
        set_status(tier_dir, "damaged", f"limited pass: {e}")
        return "damaged"
    gpu_sample(client, model, tier_dir, "v3_limit")   # loaded at v3's 65,536 tokens: where a 32 GB card spills
    kill, why, g, m = kill_verdict(rows(train_run.eval_path(tier_dir, label, "holdout_v3", 1)),
                                   [train_run.eval_path(tier_dir, mlx_tag, "holdout_v3", k) for k in range(1, a.passes + 1)],
                                   a.kill_points)
    log(f"{model}: kill rule {'KILL' if kill else 'pass'}: {why}", tier_dir)
    update_manifest(tier_dir, kill_rule={"kill": kill, "why": why, "gguf_pct": g, "mlx_pct": m,
                                         "jobs": len(lim), "max_points": a.kill_points})
    if kill:
        set_status(tier_dir, "killed", why)
        return "killed"
    sets = train_run.sets_for(tier)   # held-out local only for a known tier: its window is that tier's Mac
    try:   # v3 first and on its own, so the GPU is sampled while its 65,536-token load is still the loaded one
        train_run.score_model(client, model, tier_dir, a.parallel, a.passes,
                              sets={k: v for k, v in sets.items() if k == "holdout_v3"})
        gpu_sample(client, model, tier_dir, "v3_full")
        train_run.score_model(client, model, tier_dir, a.parallel, a.passes,
                              sets={k: v for k, v in sets.items() if k in GGUF_SETS and k != "holdout_v3"})
    except train_run.SetDamaged as e:
        set_status(tier_dir, "damaged", f"full scoring: {e}")
        return "damaged"
    summary = {}
    for name in [n for n in GGUF_SETS if n in sets]:
        for k in range(1, a.passes + 1):
            r = rows(train_run.eval_path(tier_dir, model, name, k))
            mr = rows(train_run.eval_path(tier_dir, mlx_tag, name, k))   # an MLX build scored before local has none
            summary[f"{name}-pass{k}"] = {"gguf": tally(r), "mlx": tally(mr)}
    s1 = [train_run.eval_path(tier_dir, model, "s1", k) for k in range(1, a.passes + 1)]
    s1_mlx = [train_run.eval_path(tier_dir, mlx_tag, "s1", k) for k in range(1, a.passes + 1)]
    p = {"gguf": chat_p95(s1), "mlx": chat_p95(s1_mlx), "parallel": a.parallel}
    log(f"{model}: chat p95 {p['gguf']['p95_s']} s over {p['gguf']['n']} requests at parallel {a.parallel} "
        f"(MLX build {p['mlx']['p95_s']} s)", tier_dir)
    update_manifest(tier_dir, scores=summary, chat_p95=p)
    return "scored"   # run_tier writes the final "scored" once the tier's serial chat pass is in too


def serial_chat(client, model, tier_dir):
    """S1's chat requests one at a time (no queueing behind other requests), after one untimed warm request: the
    single-user latency a charter's p95 means."""
    chat = [c for c in suite.cases() if c["family"].startswith("chat_")]
    req = suite.request(chat[0], model)
    client.post(req["path"], req["body"], timeout=1800)
    train_run.score_model(client, model, tier_dir, 1, 1, sets={"s1": (lambda: chat, suite.request, suite.score)},
                          label=model + "-serial")
    p = chat_p95([train_run.eval_path(tier_dir, model + "-serial", "s1", 1)])
    log(f"{model}: serial chat p95 {p['p95_s']} s over {p['n']} requests", tier_dir)
    update_manifest(tier_dir, chat_p95_serial=dict(p, parallel=1))


def gpu_sample(client, model, tier_dir, when):
    """Record whether the loaded model is wholly in GPU memory now; warn when it is not (its seconds are then
    partly host seconds, not a GPU number)."""
    whole, ps = on_gpu_whole(client, model)
    update_manifest(tier_dir, **{f"gpu_whole_{when}": whole, f"ps_{when}": ps})
    if whole is False:
        log(f"{model}: WARNING not wholly in GPU memory at {when} ({ps}): its seconds are not a GPU number", tier_dir)
    return whole


def on_gpu_whole(client, model):
    """(whole, ps entry): True when the loaded model sits in GPU memory entirely (size_vram == size), None when it
    is not loaded right now."""
    names = (model, model + ":latest")   # Ollama lists a local name with its implicit tag (measured on 0.40.8)
    ps = next((x for x in client.get("/api/ps").get("models", []) if {x.get("name"), x.get("model")} & set(names)), {})
    if not ps:
        return None, {}
    return ps.get("size_vram", 0) >= ps.get("size", 1), {k: ps.get(k) for k in ("size", "size_vram")}


# Q4_K_M GGUF bytes per tier, the same for every adapter on a base (gguf_bytes in every gguf-manifest.json of
# train-v3-20261116, train-r4-20261123, train-r5-20261128 and the gate1 runs). Any other quant is sized as bf16, the
# largest (the 4B merged weights are 9.32 GB, 3.44 times its Q4_K_M), so preflight errs toward refusing.
Q4_K_M_BYTES = {"2b": 1274396672, "4b": 2708804512, "9b": 5629109184, "pro": 21166758272}


def gguf_estimate(tier, quant):
    return Q4_K_M_BYTES.get(tier, 0) * (1.0 if quant.upper() == "Q4_K_M" else 3.5)


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30",
       "-o", "ServerAliveCountMax=4"]   # the self-test points this at a local stand-in


def host_sh(host, cmd, timeout=600, stdin=None):
    """(rc, out) of `cmd` run on `host` over ssh. The rc is read from a last line the command prints itself
    (`rc=N`), not from ssh's own exit status; a reply without that line (refused, gated, cut) is rc 255."""
    try:
        p = subprocess.run(SSH + [host, f"{cmd}; echo rc=$?"], stdin=stdin if stdin is not None else subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return 255, f"{type(e).__name__}: {str(e)[:160]}"
    lines = p.stdout.rstrip("\n").splitlines()
    if lines and lines[-1].startswith("rc=") and lines[-1][3:].isdigit():
        return int(lines[-1][3:]), "\n".join(lines[:-1])
    return 255, ((p.stdout or "") + (p.stderr or "")).strip()[-300:] or f"ssh exit {p.returncode}, no reply"


def host_free(host, d):
    """(free bytes or None, why) in `d` on `host`, made first. `d` is relative to the remote home unless absolute."""
    rc, out = host_sh(host, f"mkdir -p {shlex.quote(d)} && test -w {shlex.quote(d)} && df -Pk {shlex.quote(d)} | tail -1",
                      timeout=120)
    f = out.split()
    if rc != 0 or len(f) < 4 or not f[3].isdigit():
        return None, f"{host}:{d} not writable or unreadable (rc {rc}): {out[-160:]}"
    return int(f[3]) * 1024, ""


def host_sha(host, path):
    """The sha256 of `path` on `host`, or "" when it cannot be read."""
    q = shlex.quote(path)
    rc, got = host_sh(host, f"(shasum -a 256 {q} 2>/dev/null || sha256sum {q}) | cut -d' ' -f1", timeout=1800)
    got = got.strip()
    return got if rc == 0 and len(got) == 64 else ""


def fetch_to_host(box, remote, sha, size, a, attempts=2, name=None):
    """Stream the GGUF from the box to --pull-host over ssh, check its sha256 there, and only then give it its name.
    The bytes pass through this machine in a pipe and are never written to its disk (2026-12-06: this MacBook had
    9 GiB free against its 20 GB floor, and the Mac check runs on the Mini anyway). The host keeps its own floor,
    --pull-host-floor-gb (default the same 20 GB)."""
    host, d = a.pull_host, a.pull_dir
    floor = getattr(a, "pull_host_floor", train_run.DISK_FLOOR)
    dest = f"{d.rstrip('/')}/{name or os.path.basename(remote)}"
    part, q = dest + ".part", shlex.quote
    if len(sha or "") != 64 or any(c not in "0123456789abcdef" for c in sha):   # "" would equal an unread "" there
        return f"failed: no sha256 from the box ({sha!r:.20})"
    free, why = host_free(host, d)
    if free is None:
        return "failed: " + why
    if size + floor > free:
        return f"skipped: {host} needs {size / 1e9:.2f} GB plus a {floor / 1e9:g} GB floor, {free / 1e9:.2f} GB free"
    last = ""
    for k in range(1, attempts + 1):
        r, w = os.pipe()
        with tempfile.TemporaryFile() as out:   # never a PIPE: a chatty ssh must not block the stream it serves
            try:
                p = subprocess.Popen(SSH + [host, f"cat > {q(part)}; echo rc=$?"], stdin=r, stdout=out, stderr=out)
            except OSError as e:
                os.close(r)
                os.close(w)
                return f"failed: ssh {type(e).__name__}: {str(e)[:160]}"
            os.close(r)
            err = None
            try:
                box.get(remote, f"/dev/fd/{w}")
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:160]}"
            finally:
                os.close(w)
            try:
                p.wait(timeout=600)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            out.seek(0)
            said = out.read().decode(errors="replace").strip().splitlines()
        if err is None:   # the bytes on the host are the only proof: a cut or gated ssh leaves a short or no .part
            got = host_sha(host, part)
            if got == sha:
                rc, mv = host_sh(host, f"mv -f {q(part)} {q(dest)}", timeout=120)
                if rc == 0 or host_sha(host, dest) == sha:   # a reply lost after the rename is not a failed rename
                    if rc != 0:
                        host_sh(host, f"rm -f {q(part)}", timeout=120)   # gone if the rename ran; never left behind
                    return f"pulled {host}:{dest}"
                err = f"mv on {host}: {mv[-160:]}"
            else:
                err = f"sha256 {got[:12] or 'unread'} on {host}, {sha[:12]} on the box"
        if said[-1:] != ["rc=0"]:   # a cut or gated stream: what ssh said is the reason to read
            err += f"; ssh said: {(said[-1] if said else 'nothing')[:120]}"
        host_sh(host, f"rm -f {q(part)}", timeout=120)
        last = f"failed: {err}" + (f" (attempt {k} of {attempts})" if attempts > 1 else "")
    return last


def fetch_gguf(box, tier, tier_dir, remote, sha, a, name=None, attempts=2):
    """Bring the GGUF here only for a tier named in --pull (a Mac's own latency and memory check of a finalist), and
    only when the disk allows (size plus train_run.DISK_FLOOR). With --pull-host it goes to that machine instead
    and never touches this disk. Every score, held-out local included, is the box's."""
    if tier not in a.pull:
        return f"not pulled: scored on the box; --pull {tier} brings it here for a Mac check"
    if getattr(a, "pull_host", ""):
        try:
            code, size = box.sh(f"stat -c %s {remote}", timeout=60)
            if code != 0 or not size.strip().isdigit():
                return "skipped: size unreadable"
            return fetch_to_host(box, remote, sha, int(size), a, attempts=attempts, name=name)
        except Exception as e:
            return f"failed: {type(e).__name__}: {str(e)[:160]}"
    dest = os.path.join(tier_dir, os.path.basename(remote))
    try:
        code, size = box.sh(f"stat -c %s {remote}", timeout=60)
        short = train_run.disk_short(tier_dir, int(size)) if code == 0 and size.strip().isdigit() else "size unreadable"
        if short:
            return "skipped: " + short
        box.get(remote, dest + ".part")
        h = hashlib.sha256()
        with open(dest + ".part", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            os.remove(dest + ".part")
            return f"failed: sha256 {h.hexdigest()[:12]} here, {sha[:12]} on the box"
        os.replace(dest + ".part", dest)
        return "pulled " + dest
    except Exception as e:
        if os.path.exists(dest + ".part"):
            os.remove(dest + ".part")
        return f"failed: {type(e).__name__}: {str(e)[:160]}"


def step(box, name, cmd, tier_dir, max_s, marker=None):
    code, out = box.run_long(name, cmd, max_s=max_s, poll_s=15)
    tail = out.strip().splitlines()[-3:] if out.strip() else []
    log(f"{name}: exit {code} {tail}", tier_dir)
    if code != 0 or (marker and marker not in out):
        raise RuntimeError(f"{name} failed (exit {code}): {' | '.join(tail)[-300:]}")
    return out


def build_tier(box, tier, tier_dir, mlx_tag, modelfile, quant):
    """Merge, convert, quantize, import. Returns the manifest facts; raises on any failed step."""
    model, hf_id = gguf_model(mlx_tag), TIERS[tier][0]
    box.sh("rm -rf /workspace/base /workspace/out /workspace/gguf && mkdir -p /workspace/out /workspace/gguf", timeout=300)
    box.put(os.path.join(tier_dir, "adapter.tar"), "/workspace/adapter.tar")
    box.sh("cd /workspace && tar xf adapter.tar -C out && rm -f adapter.tar && ls out/adapter", timeout=300)
    step(box, f"base-{tier}", "python -c \"from huggingface_hub import snapshot_download as s; "
         f"s('{hf_id}', local_dir='/workspace/base')\"", tier_dir, 3600)
    out = step(box, f"merge-{tier}", "python /workspace/gguf_box.py --base /workspace/base --adapter "
               "/workspace/out/adapter --out /workspace/out", tier_dir, 5400, marker="MERGE FACTS ")
    merge = json.loads(next(l for l in out.splitlines() if l.startswith("MERGE FACTS "))[len("MERGE FACTS "):])
    box.sh("rm -rf /workspace/base", timeout=600)
    bf16 = f"/workspace/gguf/{model}-bf16.gguf"
    step(box, f"convert-{tier}", f"python /workspace/llama.cpp/convert_hf_to_gguf.py /workspace/out/merged "
         f"--outtype bf16 --no-mtp --outfile {bf16}", tier_dir, 5400)
    box.sh("rm -rf /workspace/out", timeout=600)
    gguf = f"/workspace/gguf/{model}-{quant}.gguf"
    step(box, f"quantize-{tier}", f"/workspace/llama.cpp/build/bin/llama-quantize {bf16} {gguf} {quant} $(nproc) "
         f"&& rm -f {bf16}", tier_dir, 5400)
    code, sha = box.sh(f"sha256sum {gguf} | cut -d' ' -f1", timeout=1800)
    code, size = box.sh(f"stat -c %s {gguf}", timeout=60)
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as f:
        f.write(modelfile.replace("{gguf}", gguf))
    box.put(f.name, "/workspace/gguf/Modelfile")
    os.remove(f.name)
    step(box, f"create-{tier}", f"ollama create {model} -f /workspace/gguf/Modelfile", tier_dir, 3600)
    return {"gguf": gguf, "gguf_sha256": sha.strip(), "gguf_bytes": int(size.strip() or 0), "quant": quant,
            "merge": merge, "modelfile": modelfile}


def check_import(client, model, modelfile, quant):
    """None when the imported model carries the library's renderer, parser and parameters and is a GGUF of the
    quant asked for; else what differs (the tier stops before any request is scored)."""
    show = client.post("/api/show", {"model": model}, timeout=120)
    text, det = show.get("modelfile") or "", show.get("details") or {}
    bad = [l for l in modelfile.splitlines() if l.startswith(("RENDERER", "PARSER")) and l not in text]
    params = show.get("parameters") or ""
    for l in modelfile.splitlines():
        if l.startswith("PARAMETER "):
            k, v = l.split(" ", 2)[1:]
            if not any(p.split(None, 1) == [k, v] for p in params.splitlines()):
                bad.append(l)
    if det.get("format") != "gguf":
        bad.append(f"format {det.get('format')}")
    if str(det.get("quantization_level", "")).upper() != quant.upper():
        bad.append(f"quantization {det.get('quantization_level')}")
    return ("does not match the library: " + "; ".join(bad)) if bad else None


def host_of(box):
    """The box's measured host; RAM is also capped at what Daytona says the box has (under cgroup v1 there is no
    memory.max, and MemTotal is the machine's RAM, not the box's)."""
    code, out = box.sh(HOST_CMD, timeout=60)
    host = parse_host(out)
    mem = box.info.get("memory")
    if isinstance(mem, (int, float)) and mem > 0:
        host["ram_gb"] = min(host["ram_gb"], float(mem))
    return host


def run_tier(box, client, tier, a, facts, host_info, root):
    tier_dir = os.path.join(a.train_root, tier)
    st = status(tier_dir)
    if st.get("stage") in FINAL:
        log(f"{tier}: already {st['stage']} ({st.get('why', '')[:120]}); skipped", root)
        return st["stage"]
    mlx_tag = json.load(open(os.path.join(tier_dir, "manifest.json")))["tag"]
    model, quant = gguf_model(mlx_tag), a.quant[tier]
    host = host_of(box)
    short = host_short(host, tier)
    update_manifest(tier_dir, box=host_info, host_measured=host, llama_cpp={"tag": LLAMA_CPP_TAG, "commit": LLAMA_CPP_COMMIT},
                    ollama_version=OLLAMA_VERSION, library=facts["library"].get(tier), think=suite.THINK)
    if short:
        log(f"{tier}: REFUSED before downloading anything: this box has {short}", root)
        set_status(tier_dir, "refused", f"host: {short}", host=host)
        return "refused"
    try:
        built = build_tier(box, tier, tier_dir, mlx_tag, facts["modelfile"][tier], quant)
    except RuntimeError as e:   # a failed merge, convert, quantize or import is this tier's, not the box's
        if box.gone():
            raise
        log(f"{tier}: build STOPPED: {e}", root)
        set_status(tier_dir, "stopped", f"build: {e}")
        box.sh(f"ollama rm {model}; rm -rf /workspace/base /workspace/out /workspace/gguf", timeout=600)
        return "stopped"
    update_manifest(tier_dir, **built)
    want = getattr(a, "expect_sha", {}).get(tier)
    if want:   # a rebuild meant to reproduce known bytes stops before its first scored case when it does not
        update_manifest(tier_dir, gguf_sha256_expected=want, gguf_sha256_match=built["gguf_sha256"] == want)
        if built["gguf_sha256"] != want:
            log(f"{tier}: STOPPED before scoring: GGUF sha256 {built['gguf_sha256'][:12] or 'unread'} is not the "
                f"expected {want[:12]}", root)
            kept = "not kept: no --pull-host"
            if getattr(a, "pull_host", "") and tier in a.pull:   # the bytes that did not reproduce, kept to diff; one
                kept = fetch_gguf(box, tier, tier_dir, built["gguf"], built["gguf_sha256"], a,   # try, never *.gguf
                                  name=os.path.basename(built["gguf"]) + f".mismatch-{built['gguf_sha256'][:12]}",
                                  attempts=1)
            update_manifest(tier_dir, gguf_download=kept)
            set_status(tier_dir, "stopped", f"gguf sha256 {built['gguf_sha256'] or 'unread'} is not the expected {want}",
                       gguf_download=kept)
            box.sh(f"ollama rm {model}; rm -rf /workspace/gguf", timeout=600)
            return "sha mismatch"   # its own box closes on this (one_box); recorded as "stopped", final
        log(f"{tier}: GGUF sha256 {want[:12]} is the expected one", tier_dir)
    early = None
    if getattr(a, "pull_host", "") and tier in a.pull:   # to the host now, before the hours of scoring: a gated or cut
        early = fetch_gguf(box, tier, tier_dir, built["gguf"], built["gguf_sha256"], a)   # ssh then still leaves the
        log(f"{tier}: GGUF {early} (before scoring)", tier_dir)                               # end-of-tier pull to retry
        update_manifest(tier_dir, gguf_download=early)   # on the record now: a box lost while scoring keeps it
    why = check_import(client, model, facts["modelfile"][tier], quant)
    info, why_not = probe(client, model + ":latest")   # probe matches /api/tags names exactly
    whole, ps = on_gpu_whole(client, model)   # loaded by the probe at 4,096 tokens
    update_manifest(tier_dir, import_check=why or "ok", probe=info, gpu_whole_probe=whole, ps_probe=ps)
    log(f"{tier}: {model} imported: {why or 'matches the library'}; probe {info} -> {why_not or 'ok'}; "
        f"on GPU whole: {whole} {ps}", tier_dir)
    if why or why_not:
        set_status(tier_dir, "stopped", why or why_not)
        return "stopped"
    stage = evaluate(client, model, tier_dir, mlx_tag, a, tier)
    if stage == "scored" and tier in a.serial_chat:
        serial_chat(client, model, tier_dir)   # a box lost here leaves the tier unfinished: a new box redoes it
    if early and early.startswith("pulled "):
        pulled = early
    elif stage == "scored":
        pulled = fetch_gguf(box, tier, tier_dir, built["gguf"], built["gguf_sha256"], a)
    else:   # a failed early pull stays the reason, not "the tier is killed"
        pulled = early or f"not pulled: the tier is {stage}"
    open(os.path.join(tier_dir, f"Modelfile.{model}"), "w").write(
        facts["modelfile"][tier].replace("{gguf}", "./" + os.path.basename(built["gguf"])))
    update_manifest(tier_dir, gguf_download=pulled)
    log(f"{tier}: GGUF {pulled}", tier_dir)
    if stage == "scored":   # final only now, after the pull: a reader of "scored" finds the GGUF already here or never
        # coming (2026-11-29: "scored" was written at 12:19, the 9B's pull landed at 12:24, and a chain reading the
        # status in between dropped the tier). Every scored row is written, so a rerun rescoring costs a rebuild.
        set_status(tier_dir, "scored", "every set scored" + (", serial chat pass in" if tier in a.serial_chat else ""),
                   passes=a.passes, gguf_download=pulled)
    box.sh(f"ollama rm {model}; rm -rf /workspace/gguf", timeout=600)
    return stage


def run_shipped(client, a, root):
    """The shipped tags on --shipped-sets (v1, v2, S1 and held-out local at each tier's own Mac window), digest checked
    on the box too (refused on a mismatch, nothing scored).
    A pull or probe that fails for any reason (a box evicted or capped mid-pull included) marks that tag "refused"
    with the reason and this box moves on: "refused" is not final, so the run exits 5 and a rerun scores it."""
    d = a.shipped_run
    for t, want in SHIPPED.items():
        sets = {k: v for k, v in train_run.sets_for(t).items() if k in a.shipped_sets}
        tag, label = SHIPPED_TAG.format(t), f"shipped-{t}"
        prev = status(d).get(label, {})
        if shipped_done(prev, a.shipped_sets):
            continue
        try:
            pulled = client.post("/api/pull", {"model": tag, "stream": False}, timeout=3600).get("status")
        except Exception as e:
            pulled = f"error {type(e).__name__}: {str(e)[:160]}"
        info, why_not = probe(client, tag, expect_digest=want)
        log(f"{tag}: pull {pulled}; probe {info} -> {why_not or 'ok'}", d)
        if why_not:
            mark_shipped(d, label, "refused", why_not, probe=info, **kept(prev))
            continue
        try:
            train_run.score_model(client, tag, d, a.parallel, a.passes, sets=sets, label=label)
        except train_run.SetDamaged as e:   # this tag's, not the box's: the other tags are still scored on this box
            log(f"{tag}: DAMAGED: {e}", d)
            mark_shipped(d, label, "damaged", str(e)[:300], probe=info, **kept(prev))
            drop_tag(client, tag)
            continue
        p = chat_p95([train_run.eval_path(d, label, "s1", k) for k in range(1, a.passes + 1)]) if "s1" in sets else {}
        if p:
            log(f"{tag}: chat p95 {p['p95_s']} s over {p['n']} requests at parallel {a.parallel}", d)
        # a narrower run (--shipped-sets local) adds to what the label has, never forgets it: else the next default
        # run would buy a box to rescore sets whose rows are all here
        old = kept(prev)
        done = list(dict.fromkeys(old.get("sets", []) + list(sets)))
        if p:
            old["chat_p95"] = dict(p, parallel=a.parallel)
        mark_shipped(d, label, "scored", ", ".join(done) + " scored", probe=info, **dict(old, sets=done))
        drop_tag(client, tag)


def kept(prev):
    """What a label's record carries through any later mark (refused, damaged, a narrower scored run): the sets it has
    scored (a label scored before its status named them scored OLD_SHIPPED_SETS) and its chat p95."""
    out = {}
    sets = prev.get("sets", list(OLD_SHIPPED_SETS) if prev.get("stage") == "scored" else [])
    if sets:
        out["sets"] = list(sets)
    if "chat_p95" in prev:
        out["chat_p95"] = prev["chat_p95"]
    return out


def drop_tag(client, tag):
    """Best effort: the box's copy of a shipped tag is deleted once its scoring is over, scored or not."""
    try:
        client._req("DELETE", "/api/delete", {"model": tag}, timeout=120)
    except Exception:
        pass


def mark_shipped(d, label, stage, why, **extra):
    p = os.path.join(d, "gguf-status.json")
    with LOCK:
        all_ = json.load(open(p)) if os.path.exists(p) else {}
        all_[label] = {"stage": stage, "why": why, **extra}
        json.dump(all_, open(p, "w"), indent=1)


OLD_SHIPPED_SETS = ("holdout", "holdout_v2", "s1")   # what a shipped label scored before its status named its sets


def shipped_done(st, want):
    """A shipped label is done when it is final and its status names every set this run wants scored: one scored
    before held-out local was a shipped set is scored again for local alone (its other rows are skipped)."""
    return st.get("stage") in FINAL and set(want) <= set(st.get("sets", OLD_SHIPPED_SETS))


def shipped_todo(a):
    """The shipped labels not yet done for this run's --shipped-sets."""
    done = status(a.shipped_run) if os.path.exists(os.path.join(a.shipped_run, "gguf-status.json")) else {}
    return [t for t in SHIPPED if not shipped_done(done.get(f"shipped-{t}", {}), a.shipped_sets)]


def has_work(a, tiers, shipped):
    """True while a group has a tier not in a final stage, or shipped tags still to score. A group without work
    buys no box (a rerun after the Pro scored must not pay 20 minutes of setup to skip it)."""
    return any(status(os.path.join(a.train_root, t)).get("stage") not in FINAL for t in tiers) or bool(
        shipped and shipped_todo(a))


def install_stop(signals=(signal.SIGINT, signal.SIGTERM, signal.SIGHUP)):
    """On each signal, set STOP first, then run the handler installed before (lease's, which deletes every box).
    STOP first: a worker that sees its box deleted must find STOP already set, or it reads an eviction and buys
    another box. Main thread only, after lease.install()."""
    for sig in signals:
        prior = signal.getsignal(sig)

        def handler(signum, frame, prior=prior):
            STOP.set()
            if callable(prior):
                prior(signum, frame)
            else:
                raise SystemExit(128 + signum)
        signal.signal(sig, handler)


def close_box(box):
    """Delete the box now (the cap timer): its Lease when it has one, else its own exit."""
    try:
        if getattr(box, "lease", None) is not None:
            box.lease.release()
        else:
            box.__exit__(None, None, None)
    except Exception as e:
        log(f"close at the cap: {type(e).__name__}: {str(e)[:120]} (the box TTL still ends it)")


def one_box(a, gpu, tiers, shipped, facts, rid, root):
    """One leased box for a group of tiers (and the shipped tags when `shipped`). Returns (status, dollars).
    A timer closes the box at the cap's deadline (eval_run's: cap less spend less teardown, at this box's rate), so a
    long tier cannot run past the cap; STOP (main's Ctrl-C or signal) ends the box before its next tier."""
    with TrainBox([gpu], "gguf-" + os.path.basename(root), max_minutes=a.max_minutes,
                  log=lambda m: log(m, root), owner=a.owner, reservation=rid) as box:
        g = gpu_name(box.info)
        price = rate(g, box.info.get("cpu"), box.info.get("memory"))
        t0 = time.time()
        cost = lambda: (time.time() - t0) / 3600 * price  # noqa: E731
        deadline = t0 + max(0.0, a.cap_of(gpu) - a.spent_of(gpu) - price * TEARDOWN_HOURS) / price * 3600
        capped = threading.Event()

        def at_cap():
            capped.set()
            log(f"STOP: {gpu} cap ${a.cap_of(gpu)} reached mid-box: closing it", root)
            close_box(box)
        timer = threading.Timer(max(0.0, deadline - time.time()), at_cap)
        timer.daemon = True
        timer.start()
        done = threading.Event()

        def watch():   # a box whose Lease formed after the signal handler ran is closed here
            while not done.wait(1):
                if STOP.is_set():
                    log(f"STOP: closing {gpu} box {box.info.get('id', '')[:8]}", root)
                    close_box(box)
                    return
        threading.Thread(target=watch, daemon=True).start()
        log(f"box {box.info['id'][:8]} {g}, {box.info.get('cpu')} vCPU, {box.info.get('memory')} GB RAM, "
            f"{box.info.get('disk')} GB disk at ${price:.4f}/h; closes at the cap in "
            f"{(deadline - t0) / 60:.0f} min", root)

        def ended():
            return "stopped" if STOP.is_set() else "cap" if capped.is_set() or time.time() >= deadline else None
        try:
            if ended():   # STOP was set while the box was being created
                return ended(), cost()
            if not has_work(a, tiers, shipped):   # backstop: run_group checks this before buying the box
                log(f"{gpu}: nothing left to do", root)
                return "done", cost()
            box.sh("mkdir -p /workspace", timeout=60)
            host = host_of(box)   # before any setup: a box too small for every tier it holds costs no setup
            todo = [t for t in tiers if status(os.path.join(a.train_root, t)).get("stage") not in FINAL]
            short = {t: host_short(host, t) for t in todo}
            if todo and not shipped and all(short.values()):
                for t in todo:
                    log(f"{t}: REFUSED before any setup or download: this box has {short[t]}", root)
                    set_status(os.path.join(a.train_root, t), "refused", f"host: {short[t]}", host=host)
                return "refused", cost()
            for name, cmd in (("boot", BOOT), ("llama", GGUF_SETUP)):
                code, out = box.run_long(name, cmd, max_s=2400, poll_s=15)
                log(f"{name} exit {code}: {out.strip().splitlines()[-2:] if out.strip() else ''}", root)
                if code != 0:
                    return ended() or f"{name} failed", cost()
            box.put(os.path.join(HERE, "gguf_box.py"), "/workspace/gguf_box.py")
            box.put(os.path.join(HERE, "box_train.py"), "/workspace/box_train.py")
            host_info = dict(box.info, host=host, gpu=g, rate_per_h=round(price, 4))
            host_info.pop("started_at", None)
            log(f"box measured: {host}; {box.info.get('nvidia_smi')}", root)
            client = box.ollama()
            for tier in tiers:
                if ended():
                    log(f"{gpu}: {ended()} before {tier}", root)
                    return ended(), cost()
                got = run_tier(box, client, tier, a, facts, host_info, root)
                log(f"{tier}: {got}", root)
                if got == "sha mismatch":   # "stop and report": nothing more is scored on this box (other GPU groups,
                    log(f"{gpu}: STOP: {tier} rebuilt to other bytes than --expect-sha; closing the box "   # on boxes
                        f"before any later tier or shipped tag", root)                                     # of their
                    return f"sha mismatch ({tier})", cost()                                                 # own, go on
            if shipped:
                if ended():
                    log(f"{gpu}: {ended()} before the shipped tags", root)
                    return ended(), cost()
                run_shipped(client, a, root)
            return "done", cost()   # the work finished: past the deadline or not, it is done
        except Exception as e:
            why = f"{type(e).__name__}: {str(e)[:300]}"
            if ended():   # the cap timer or a signal closed the box: that, not an eviction, ended it
                log(f"box closed ({ended()}): {why}", root)
                return ended(), cost()
            gone = box.gone()
            log(f"box lost or step failed: {why}; gone={gone}", root)
            return ("evicted" if gone else "failed: " + why), cost()
        finally:
            timer.cancel()
            done.set()


def meter_call(a, args):
    """One meter subprocess at a time (RESERVE_LOCK); returns the CompletedProcess."""
    with RESERVE_LOCK:
        return subprocess.run([sys.executable, a.meter] + args, capture_output=True, text=True)


def progress(a, tiers, shipped):
    """Rows and tier verdicts written so far for this group: a box that changes neither made no progress."""
    n = 0
    dirs = [os.path.join(a.train_root, t) for t in tiers] + ([a.shipped_run] if shipped else [])
    for d in dirs:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith(("eval-gguf-", "eval-shipped-")) or f == "gguf-status.json":
                    n += sum(1 for _ in open(os.path.join(d, f)))
    return n


now = time.time   # the box clock for settles; tests advance it


def run_group(a, gpu, tiers, shipped, facts, root):
    """Boxes for one GPU type until the group is done: a new box only after an eviction, never after a stop, the cap
    or a refusal, and never a third after two evictions in a row that wrote nothing. Every reservation is settled,
    whatever ends the box."""
    import capacity
    status_, stale, attempt = "not started", 0, -1
    waiter = capacity.CapacityWait(getattr(a, "capacity_wait_hours", 12.0), sleep=STOP.wait)
    boxes = 0   # a create that never came up for lack of capacity is not a box (2026-11-20: see capacity.py)
    while boxes < 4:
        attempt = boxes
        if STOP.is_set():
            status_ = "stopped"
            break
        if not has_work(a, tiers, shipped):
            log(f"{gpu}: every tier and tag is final; no box", root)
            status_ = "done"
            break
        if a.spent_of(gpu) + rate(gpu) * (TEARDOWN_HOURS + MIN_BOX_HOURS) >= a.cap_of(gpu):
            log(f"STOP: {gpu} cap ${a.cap_of(gpu)}: ${a.cap_of(gpu) - a.spent_of(gpu):.2f} left, under one useful "
                "box slice; no box", root)
            status_ = "cap"
            break
        hours = max(0.25, (a.cap_of(gpu) - a.spent_of(gpu)) / rate(gpu))
        charter = os.path.expanduser(os.environ.get("GRUX_SWING_CHARTER", ""))
        r = meter_call(a, ["reserve", "--lane", a.meter_lane, "--hours", f"{hours:.3f}", "--gpu",
                           gpu.replace("-", ""), "--purpose", "measure", "--charter", charter])
        rid = r.stdout.strip()
        if r.returncode != 0 or not rid:
            log(f"STOP: the spend meter refused the {gpu} box (exit {r.returncode}): {r.stderr.strip()[:200]}", root)
            return "meter refused"
        t_box, before, cost, short, s_ = now(), progress(a, tiers, shipped), None, False, None
        try:
            status_, cost = one_box(a, gpu, tiers, shipped, facts, rid, root)
        except Exception as e:   # a box reclaimed while it starts raises from create
            log(f"{gpu} box {attempt + 1} never came up: {type(e).__name__}: {str(e)[:160]}", root)
            # a box that billed and then failed (train_box marks it) books its real time below, never $0
            status_, cost, short = "evicted", None if getattr(e, "box_created", False) else 0.0, capacity.is_capacity(e)
        finally:   # settled on every way out, a SystemExit or a full disk included; a shortage created nothing
            held = capacity.settle_hours((now() - t_box) / 3600, short)
            s_ = meter_call(a, ["settle", rid, "--hours", f"{held:.4f}"])
            a.add_spent(gpu, cost if cost is not None else held * rate(gpu))
            try:
                log(f"{gpu} settle {rid}: exit {s_.returncode} {(s_.stdout or s_.stderr).strip()[:160]}", root)
            except OSError:
                pass
        if s_.returncode != 0:   # an unsettled reservation counts its full estimate all week: buy nothing more
            log(f"STOP: the spend meter refused the {gpu} settle of {rid} (exit {s_.returncode})", root)
            return status_ if status_ == "done" else "settle refused"
        if short:
            if waiter.wait(lambda m: log(f"{gpu}: {m}", root)):
                continue
            status_ = f"no capacity: no {gpu} box came up in {waiter.hours:g} h"
            log(f"STOP: {status_}", root)
            break
        boxes += 1
        if cost:
            waiter.reset()
        elif status_ == "evicted" and not STOP.is_set():
            time.sleep(30)   # a create error that is not a capacity shortage still uses a box, as before
        log(f"{gpu} box {attempt + 1}: {status_}, spent about ${a.spent_of(gpu):.2f}", root)
        if status_ != "evicted":
            break
        stale = stale + 1 if progress(a, tiers, shipped) == before else 0
        if stale >= 2:
            log(f"STOP: two {gpu} boxes in a row ended with no new rows; not buying another", root)
            status_ = "evicted twice without progress"
            break
    return status_


def local_gaps(a, tiers, shipped):
    """A tier, or a shipped tag asked for local, that is "scored" without a full pass 1 of held-out local. A rerun skips
    a final tier, so a tier scored before local was a box set (2026-12-01) would otherwise exit 0 with no local row."""
    n, out = len(train_run.holdout_local.cases()), []
    for t, st in tiers.items():
        if st.get("stage") != "scored":
            continue
        d = os.path.join(a.train_root, t)
        try:
            model = gguf_model(json.load(open(os.path.join(d, "manifest.json")))["tag"])
        except (OSError, ValueError, KeyError) as e:
            out.append(f"{t}: scored, but its model name is unreadable ({type(e).__name__})")
            continue
        have = {r.get("case") for r in rows(train_run.eval_path(d, model, "local", 1))}
        if len(have) < n:
            out.append(f"{t}: scored with {len(have)} of {n} held-out local rows (scored before local was a box set: "
                       "move its gguf-status.json aside and rerun to rebuild and score it)")
    for label, st in shipped.items():
        if "local" in a.shipped_sets and st.get("stage") == "scored":
            have = {r.get("case") for r in rows(train_run.eval_path(a.shipped_run, label, "local", 1))}
            if len(have) < n:
                out.append(f"{label}: scored with {len(have)} of {n} held-out local rows")
    return out


def verdict(result, tiers, shipped=None):
    """What keeps the run from exiting 0: a group that did not finish, a tier or shipped tag that was not scored.
    "killed" is a result (the kill rule did its job, its reason is recorded) and exits 0; "stopped" (a failed build,
    import or probe), "refused", "damaged" and never reached do not."""
    bad = [f"{g}: {r}" for g, r in result.items() if r != "done"]
    bad += [f"{t}: {st.get('stage')} ({st.get('why', '')[:120]})" for t, st in tiers.items()
            if st.get("stage") not in ("scored", "killed")]
    bad += [f"{label}: {st.get('stage')} ({st.get('why', '')[:120]})" for label, st in (shipped or {}).items()
            if st.get("stage") != "scored"]
    return bad


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="this run's log, manifest, spend and status")
    ap.add_argument("--train-root", required=True, help="the trained tiers' run dirs: <root>/<tier>/adapter.tar")
    ap.add_argument("--tiers", default="2b,4b,9b,pro")
    ap.add_argument("--shipped-run", default="", help="row dir for the shipped tags (default <run>/shipped)")
    ap.add_argument("--no-shipped", dest="shipped", action="store_false")
    ap.add_argument("--gpu", default="H200", help="the box for every tier but the Pro, and the shipped tags")
    ap.add_argument("--pro-gpu", default="RTX-5090", help="the Pro's box (the charter's chat p95 is on an RTX 5090)")
    ap.add_argument("--quant", default="Q4_K_M", help="one type for every tier, or per tier: Q4_K_M,2b=Q8_0")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=4, help="as train_run scored the MLX builds (BOOT serves 4)")
    ap.add_argument("--kill-jobs", type=int, default=8, help="held-out v3 jobs per family in the limited pass")
    ap.add_argument("--kill-points", type=float, default=15.0,
                    help="stop a tier whose limited pass is more than this many points under its MLX build")
    ap.add_argument("--serial-chat", default="pro", help="tiers that also get a one-at-a-time chat latency pass")
    ap.add_argument("--pull", default="", help="tiers whose GGUF comes here for a Mac check, e.g. 9b (default none: "
                    "every score, held-out local included, is the box's)")
    ap.add_argument("--pull-pro", action="store_true", help="same as adding pro to --pull (about 21 GB)")
    ap.add_argument("--pull-host", default="", help="send the --pull GGUFs to this ssh host (e.g. me@mac-host) "
                    "instead of here: streamed, sha256 checked there, never written to this disk")
    ap.add_argument("--pull-host-floor-gb", type=float, default=train_run.DISK_FLOOR / 1e9,
                    help="free disk a pull leaves on --pull-host (default the same floor as here)")
    ap.add_argument("--pull-dir", default="grux-eval/gguf", help="directory on --pull-host, relative to its home "
                    "unless absolute")
    ap.add_argument("--expect-sha", default="", help="tier=sha256 pairs, e.g. 4b=f44d...: a tier whose rebuilt GGUF "
                    "differs stops before its first scored case and closes its box (no later tier or shipped tag on "
                    "that box); a group on another GPU, on its own box, carries on")
    ap.add_argument("--shipped-sets", default=",".join(SHIPPED_SETS), help="sets the shipped tags are scored on")
    ap.add_argument("--cap", type=float, default=30.0, help="dollars for the --gpu box group (plan: about $28)")
    ap.add_argument("--pro-cap", type=float, default=15.0, help="dollars for the --pro-gpu box group (plan: about $14)")
    ap.add_argument("--max-minutes", type=int, default=480)
    ap.add_argument("--meter", default="", help="spend meter CLI (reserve/settle) called around every box")
    ap.add_argument("--capacity-wait-hours", type=float, default=12.0,
                    help="keep retrying creates this long while the provider has no box ($0 meanwhile)")
    ap.add_argument("--meter-lane", default="grux-local")
    ap.add_argument("--owner", default="grux")
    ap.add_argument("--preflight-only", action="store_true", help="run the $0 checks and stop")
    a = ap.parse_args(argv)
    a.run, a.train_root = os.path.abspath(a.run), os.path.abspath(a.train_root)
    a.shipped_run = os.path.abspath(a.shipped_run or os.path.join(a.run, "shipped"))
    a.tiers = [t for t in a.tiers.split(",") if t]
    unknown = [t for t in a.tiers if t not in TIERS]
    if unknown:
        ap.error(f"unknown tiers {unknown}; known {list(TIERS)}")
    default, per = "Q4_K_M", {}
    for part in a.quant.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            per[k] = v
        else:
            default = part
    a.quant = {t: per.get(t, default) for t in TIERS}
    a.serial_chat = [t for t in a.serial_chat.split(",") if t]
    a.pull = [t for t in a.pull.split(",") if t] + (["pro"] if a.pull_pro else [])
    a.shipped_sets = [s for s in a.shipped_sets.split(",") if s]
    unknown = [t for t in a.pull if t not in TIERS] + [s for s in a.shipped_sets if s not in SHIPPED_SETS]
    if unknown:
        ap.error(f"unknown --pull tiers or --shipped-sets {unknown}; tiers {list(TIERS)}, sets {list(SHIPPED_SETS)}")
    if a.pull_host and not a.pull:
        ap.error("--pull-host needs --pull <tiers>: it says where a pulled GGUF goes, not which")
    if a.pull_dir.startswith("~/"):   # quoted on the host, so ~ would not expand: the home is where a relative path starts
        a.pull_dir = a.pull_dir[2:]
    if not a.pull_dir.strip("/~ ") or "\n" in a.pull_dir:
        ap.error(f"--pull-dir {a.pull_dir!r} is not a directory to write into")
    sha_of = {}
    for part in [x for x in a.expect_sha.split(",") if x.strip()]:
        k, _, v = part.strip().partition("=")
        v = v.strip().lower()
        if k not in TIERS or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            ap.error(f"--expect-sha {part!r}: want tier=<64 hex>, tiers {list(TIERS)}")
        sha_of[k] = v
    a.expect_sha = sha_of
    idle = [k for k in sha_of if k not in a.tiers]
    if idle:
        ap.error(f"--expect-sha names {idle}, which --tiers {a.tiers} does not run: it would check nothing")
    if a.pull_host_floor_gb < 0:
        ap.error("--pull-host-floor-gb is free disk to keep, not negative")
    a.pull_host_floor = a.pull_host_floor_gb * 1e9
    a.gpu_of = {t: (a.pro_gpu if t == "pro" else a.gpu) for t in a.tiers}
    if a.shipped:
        a.gpu_of.setdefault("shipped", a.gpu)
    return a


def attach_spend(a):
    spent_path = os.path.join(a.run, "spent.json")
    spent = json.load(open(spent_path)) if os.path.exists(spent_path) else {}

    def add(gpu, x):
        with LOCK:
            spent[gpu] = round(spent.get(gpu, 0.0) + x, 4)
            try:   # closed and synced before the replace: a full disk keeps the old file (as train_run.box_loop)
                with open(spent_path + ".tmp", "w") as f:
                    json.dump(spent, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(spent_path + ".tmp", spent_path)
            except OSError as e:
                print(f"spent.json not written ({e}); spent is {spent}", file=sys.stderr)
    a.spent_of = lambda g: spent.get(g, 0.0)
    a.add_spent = add
    a.cap_of = lambda g: a.pro_cap if g == a.pro_gpu and g != a.gpu else a.cap


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.run, exist_ok=True)
    os.makedirs(a.shipped_run, exist_ok=True)
    bad, facts = preflight(a)
    json.dump({**{k: v for k, v in vars(a).items() if not callable(v)}, "llama_cpp_tag": LLAMA_CPP_TAG,
               "llama_cpp_commit": LLAMA_CPP_COMMIT, "ollama_version": OLLAMA_VERSION, "think": suite.THINK,
               "preflight": bad, "facts": facts}, open(os.path.join(a.run, "manifest.json"), "w"), indent=1)
    for n in facts.get("notes", []):
        log("NOTE " + n, a.run)
    if bad:
        log("REFUSED preflight: " + " | ".join(bad), a.run)
        json.dump({"status": "preflight refused: " + " | ".join(bad)}, open(os.path.join(a.run, "status.json"), "w"))
        sys.exit(4)
    log(f"preflight ok: {len(a.tiers)} tiers, shipped {a.shipped}, llama.cpp {LLAMA_CPP_TAG}", a.run)
    if a.preflight_only:
        return
    attach_spend(a)
    groups = {}
    for t in a.tiers:
        groups.setdefault(a.gpu_of[t], []).append(t)
    if a.shipped:
        groups.setdefault(a.gpu, [])
    groups = {g: ts for g, ts in groups.items() if has_work(a, ts, a.shipped and g == a.gpu)}   # $0: no box for done work
    lease.install()   # boxes are leased in pool threads; only the main thread can install the signal handlers
    install_stop()    # ... and STOP is set before lease's handler deletes the boxes
    with cf.ThreadPoolExecutor(max(1, len(groups))) as pool:   # one box per GPU type, side by side
        futs = {g: pool.submit(run_group, a, g, ts, a.shipped and g == a.gpu, facts, a.run) for g, ts in groups.items()}
        try:
            result = {g: f.result() for g, f in futs.items()}
        except BaseException:   # Ctrl-C or a signal (the lease handler has deleted every box): no group buys
            STOP.set()          # another, and the pool waits for each to settle its reservation
            log("STOP: interrupted; every box is deleted, waiting for the meter to settle", a.run)
            raise
    tiers = {t: status(os.path.join(a.train_root, t)) for t in a.tiers}
    json.dump({"status": result, "tiers": tiers, "spent": {g: a.spent_of(g) for g in groups}},
              open(os.path.join(a.run, "status.json"), "w"), indent=1)
    for t in a.tiers:   # a GGUF only passes through .part on its way here
        for n in os.listdir(os.path.join(a.train_root, t)):
            if n.startswith("gguf-") and n.endswith(".part"):
                os.remove(os.path.join(a.train_root, t, n))
    log(f"FINISHED: {result}; spent {[(g, round(a.spent_of(g), 2)) for g in groups]}", a.run)
    shipped_st = status(a.shipped_run)
    shipped_now = {f"shipped-{t}": shipped_st.get(f"shipped-{t}", {}) for t in SHIPPED} if a.shipped else {}
    bad = verdict(result, tiers, shipped_now) + local_gaps(a, tiers, shipped_now)
    if bad:
        log("NOT DONE: " + " | ".join(bad), a.run)
        sys.exit(5)


if __name__ == "__main__":
    main()
