"""Prints, for each raw file results/v1.json's 4B (manifest 5482e054, served as :4b and latest since 2026-12-03) is
built from, its sha256, size and the time it was last written (US Eastern, the clock of the machine that wrote it),
keyed by its path in this folder, so results/build_v1.py can verify the copies here and date each run without trusting
a checkout's file times. The rows come from two machines, so each half is printed where its files live:

  python3 sources.py mini > mini.json                        # on the Mac mini
  python3 sources.py laptop > laptop.json                    # on the MacBook Pro
  python3 sources.py merge mini.json laptop.json > SOURCES.json

mini: the local turns and file naming of the round 5 4B as scored (grux-local:4b-r5mlx, manifest 46c8bc30) and of the
4B it replaces (grux-local:4b, manifest 1de64723), with the scripts that ran them, and three manifests read from
Ollama 0.40's store, where a manifest is a blob too: 5482e054 (published), 46c8bc30 (scored) and 1de64723 (replaced).
laptop: held-out v1, held-out v2 and S1 of the published bytes (grux-local:4b-r5pub, 5482e054) and of the 4B it
replaces (grux-local:4b-shipped, 1de64723), the script and log that ran them, what Ollama's /api/show listed for each
(show-*.json), laptop/scorer.json (the sha256 of each
file of the scorer copy those runs used), and the training box's gate for the round 5 4B (seed 7, the build shipped)
with the three S1 passes it averaged, and the gate of a second seed (101), with each run's manifest (its training
recipe). mini/scorer.json is `python3 sources.py scorer ~/grux-eval/src-main` run on the Mac mini (2026-12-03).
"""
import datetime, hashlib, json, os, sys
H = os.path.expanduser("~")


def mini():
    E, B = f"{H}/grux-eval", f"{H}/.ollama/models/blobs"
    f = {}
    for run, name in (("grux-local_4b-r5mlx-local", "grux-local_4b-r5mlx-local"), ("base-grux-local_4b-local", "grux-local_4b-local")):
        for x in (".jsonl", ".meta.json"):
            f[f"mini/runs/{run}/{name}{x}"] = f"{E}/runs/{run}/{name}{x}"
    f["mini/fname-ab/fn16k-grux-local_4b-r5mlx.txt"] = f"{E}/fn16k-grux-local_4b-r5mlx.txt"
    f["mini/fname-ab/fn-grux-local_4b-16384.txt"] = f"{E}/fname-ab/fn-grux-local_4b-16384.txt"
    # The file-naming scorer both runs used (not part of this repository's recipe), its prompt and its gold labels;
    # the 92 items' HTML (fname-ab/src/) stays on the Mac mini.
    for n in ("ab.py", "score.py", "system.txt", "gold.jsonl"):
        f[f"mini/fname-ab/{n}"] = f"{E}/fname-ab/{n}"
    for n in ("params-grux-local_4b-r5mlx.txt", "params-shipped-4b.txt"):
        f[f"mini/{n}"] = f"{E}/{n}"
    for n in ("r5mlx4b.sh", "r5mlx4b.log", "run-base49.sh", "run-base49.log"):
        f[f"mini/scripts/{n}"] = f"{E}/{n}"
    for h in ("5482e054b1c867ed778cd24d9fe006b37a9ac243157851a302903fcdbff23c8d",
              "46c8bc3064bf44fe033a25725e428600016c7102a95e1a0b8e92fefea4977bfa",
              "1de6472396f279b700f1b7be43dba34003189c72b19f441380e90fee761d2024"):
        f[f"blobs/sha256-{h}"] = f"{B}/sha256-{h}"
    return f


def laptop():
    R = f"{H}/Code/AI/grux-local/results"
    L = f"{R}/laptop-eval-20261203"
    f = {"laptop/run-r5pub.sh": f"{L}/run-r5pub.sh", "laptop/run-r5pub.log": f"{L}/run-r5pub.log"}
    for m in ("r5pub", "shipped"):   # /api/show of each, read on 2026-12-03: capabilities, details, parameters
        f[f"laptop/show-{m}.json"] = f"{L}/show-{m}.json"
    for m in ("r5pub", "shipped"):
        for s, n in (("s1", ""), ("holdout", "-holdout"), ("holdout2", "-holdout2")):
            for x in (".jsonl", ".meta.json"):
                f[f"laptop/runs/grux-local_4b-{m}-{s}/grux-local_4b-{m}{n}{x}"] = f"{L}/runs/grux-local_4b-{m}-{s}/grux-local_4b-{m}{n}{x}"
    f["gate/train-r5-20261128-4b-gate.json"] = f"{R}/train-r5-20261128/4b/gate.json"
    for p in ("", "-pass2", "-pass3"):
        f[f"gate/train-r5-20261128-4b-s1{p}.jsonl"] = f"{R}/train-r5-20261128/4b/eval-grux-qwen35-4b-s1{p}.jsonl"
    f["gate/train-r5s101-20261202-4b-gate.json"] = f"{R}/train-r5s101-20261202/4b/gate.json"
    for run in ("train-r5-20261128", "train-r5s101-20261202"):   # each run's training recipe
        f[f"gate/{run}-4b-manifest.json"] = f"{R}/{run}/4b/manifest.json"
    return f


def scorer(root=None):
    """A scorer copy, file by file: the MacBook Pro's (run-r5pub.sh: src-main), or with a root the Mac mini's
    (~/grux-eval/src-main, which its run scripts use), read there as mini/scorer.json."""
    root = root or f"{H}/Code/AI/grux-local/results/laptop-eval-20261203/src-main"
    out = {}
    for d, _, names in sorted(os.walk(root)):
        if "__pycache__" in d:
            continue
        for n in sorted(names):
            p = os.path.join(d, n)
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(sorted(out.items()))


def record(files):
    out = {}
    for rel, p in files.items():
        b = open(p, "rb").read()
        out[rel] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                    "written": datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds")}
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "merge":
        a, b = (json.load(open(p)) for p in sys.argv[2:4])
        assert not set(a) & set(b), set(a) & set(b)
        print(json.dumps(dict(sorted({**a, **b}.items())), indent=1))
    elif mode == "scorer":
        print(json.dumps(scorer(os.path.expanduser(sys.argv[2]) if sys.argv[2:] else None), indent=1))
    else:
        print(json.dumps(record(mini() if mode == "mini" else laptop()), indent=1))
