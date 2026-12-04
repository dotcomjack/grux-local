#!/usr/bin/env python3
"""File naming A/B for two Ollama models: Grux 3.3.1's own naming prompt (FileNamePrompt.swift, copied verbatim to
system.txt), temperature 0, 24 tokens, think false, on the held-out set's 92 text items. The text is the HTML's visible
text, not the app's OCR, so this is a same-input comparison between models, not the app's absolute score. num_ctx is
the app's own (LocalTurn.contextTokens by memory, OpenAICompatBackend.contextTokens): 8,192 for the 8 GB tier the 2B
serves; NUM_CTX overrides. An unset num_ctx beside another caller's 16,384 forced reloads (2026-11-23, 8 s medians)."""
import html, json, os, re, sys, time, urllib.request
sys.path.insert(0, ".")
import score
SYS = open("system.txt").read()
gold = [json.loads(l) for l in open("gold.jsonl") if l.strip()]

def text_of(item):
    h = open(f"src/{item['id']}.html").read()
    h = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h\d|td|th)>", "\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", " ", h))
    return "\n".join(l.strip() for l in t.splitlines() if l.strip())

def clean(reply):
    line = next((l.strip() for l in reply.splitlines() if l.strip()), "")
    line = line.strip("\"'`*# “”‘’")
    line = re.sub(r"(?i)^file name:\s*", "", line)
    return re.sub(r"\.(pdf|png|jpe?g|txt|docx?)$", "", line, flags=re.I)

for model in sys.argv[1:]:
    ok = n = 0; ms = []; wrong = []
    for g in gold:
        if g.get("expectLeftAlone"):
            continue
        body = {"model": model, "stream": False, "think": False, "keep_alive": "5m",
                "messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": "Text from the file:\n<<<\n" + text_of(g) + "\n>>>\nFile name:"}],
                "options": {"temperature": 0, "num_predict": 24, "num_ctx": int(os.environ.get("NUM_CTX", "8192"))}}
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat",
                      json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120))
        ms.append(1000 * (time.time() - t))
        name = clean(r["message"].get("content") or "")
        miss = score.unmet_groups(name, g["must"])
        n += 1; ok += not miss
        if miss: wrong.append((g["id"], name, miss))
    ms.sort()
    print(json.dumps({"model": model, "useful": ok, "of": n, "pct": round(100 * ok / n, 1),
                      "p50_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[int(0.95 * (len(ms) - 1))])}))
    for w in wrong: print("   miss", w[0], repr(w[1]), w[2])
