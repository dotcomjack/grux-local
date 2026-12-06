#!/usr/bin/env python3
"""train_run --quantize and --sets, with no box: the names each import gets, the create command per type (none sends
no --quantize), the manifest saved per import, scoring limited to the named sets, refusals before any box, and the
default (nvfp4, every set) sending the same create command as before the option existed.

  python3 recipe/s2/test_train_run_quantize.py
"""
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
try:
    import daytona  # noqa: F401
except ImportError:   # the box SDK is not needed: the box here is a fake
    sys.modules["daytona"] = types.SimpleNamespace(**{n: object for n in (
        "CreateSandboxFromImageParams", "Daytona", "GpuType", "Image", "ListSandboxesQuery", "Resources",
        "SessionExecuteRequest")})
import train_run as t  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{detail}]"))
    if not ok:
        FAILS.append(name)


# names and parsing
check("nvfp4 keeps the plain name", t.quant_name("grux-qwen35-4b", "nvfp4") == "grux-qwen35-4b")
check("none is -bf16", t.quant_name("grux-qwen35-4b", "none") == "grux-qwen35-4b-bf16")
check("another type is -<type>", t.quant_name("grux-qwen35-4b", "mxfp8") == "grux-qwen35-4b-mxfp8")
check("the default parses to nvfp4 alone", t.parse_quantize("nvfp4") == (["nvfp4"], None))
check("a list keeps its order", t.parse_quantize("nvfp4, mxfp8,none") == (["nvfp4", "mxfp8", "none"], None))
for bad in ("q8_0", "", "nvfp4,nvfp4", "nvfp4,bf16"):
    q, why = t.parse_quantize(bad)
    check(f"--quantize {bad!r} is refused with a reason", q is None and bool(why), str((q, why)))
every = list(t.sets_for("4b"))
check("--sets all is every set for the tier", t.parse_sets("all", "4b") == (every, None), str(t.parse_sets("all", "4b")))
check("--sets local is local alone", t.parse_sets("local", "4b") == (["local"], None))
check("--sets keeps scoring order, not the order typed",
      t.parse_sets("local,holdout_v3", "4b") == (["holdout_v3", "local"], None), str(t.parse_sets("local,holdout_v3", "4b")))
for bad in ("bogus", "local,local", ""):
    s, why = t.parse_sets(bad, "4b")
    check(f"--sets {bad!r} is refused with a reason", s is None and bool(why), str((s, why)))
check("build_list with --skip-base: the trained model once per type",
      t.build_list("m", "b", True, ["nvfp4", "none"]) == [("m", "/workspace/out/merged", "nvfp4"),
                                                          ("m-bf16", "/workspace/out/merged", "none")])
check("build_list with the base: base then trained, per type",
      [n for n, _, _ in t.build_list("m", "b", False, ["nvfp4", "mxfp8"])] == ["b", "m", "b-mxfp8", "m-mxfp8"])


# one_box with a fake box: what is created, saved and scored
class Client:
    def __init__(self):
        self.posts = []

    def post(self, path, body, timeout=None):
        self.posts.append((path, body.get("model")))
        return {"message": {"content": "hi"}}


class FakeBox:
    instances = []
    fail_on = None   # a create command substring that exits 1

    def __init__(self, gpus, name, max_minutes=None, log=None, owner=None, reservation=None):
        self.info = {"gpu_type": "GpuType.H200", "id": "fakebox-0001"}
        self.cmds, self.gets, self.client = [], [], Client()
        FakeBox.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def sh(self, cmd, timeout=None):
        self.cmds.append(cmd)
        if cmd.startswith("readlink -f "):
            name = cmd.split("/library/")[1].split("/")[0]
            return 0, f"/root/.ollama/models/blobs/sha256-{name}\n"
        return 0, ""

    def run_long(self, label, cmd, max_s=None, poll_s=None):
        self.cmds.append(cmd)
        if FakeBox.fail_on and FakeBox.fail_on in cmd:
            return 1, "Error: unsupported\n"
        return 0, "success\n"

    def put(self, src, dest):
        pass

    def get(self, src, dest):
        self.gets.append(src)
        json.dump({"layers": [{"digest": "sha256:" + src.split("sha256-", 1)[1]}]}, open(dest, "w"))

    def ollama(self):
        return self.client

    def gone(self):
        return False


scored_calls = []
t.TrainBox = FakeBox
t.train = lambda box, a, run_dir: True
t.score_model = lambda client, model, run_dir, parallel, passes=1, sets=None, label=None: scored_calls.append(
    (model, list(sets)))
t.log = lambda m, run_dir: None


def args(**k):
    base = dict(gpu="H200", max_minutes=60, owner="grux", data=__file__, model="Qwen/Qwen3.5-4B", until="all",
                skip_base=True, parallel=4, passes=3, pull=False)
    base.update(k)
    return types.SimpleNamespace(**base)


def creates(box):
    return [c for c in box.cmds if c.startswith("ollama create")]


with tempfile.TemporaryDirectory() as rd:   # the default: no quants attribute, as an old caller or launcher has
    FakeBox.instances, scored_calls[:] = [], []
    st, _ = t.one_box(args(), rd, "grux-qwen35-4b", "base-qwen35-4b")
    box = FakeBox.instances[-1]
    check("default: done", st == "done", st)
    check("default: the create command is byte-identical to before --quantize",
          creates(box) == ["ollama create grux-qwen35-4b -f /workspace/Modelfile.grux-qwen35-4b --quantize nvfp4"],
          str(creates(box)))
    check("default: every set is scored", scored_calls == [("grux-qwen35-4b", every)], str(scored_calls))
    mp = os.path.join(rd, "manifest-grux-qwen35-4b.json")
    check("default: the import's manifest is saved",
          os.path.exists(mp) and json.load(open(mp))["layers"][0]["digest"] == "sha256:grux-qwen35-4b", str(os.listdir(rd)))

with tempfile.TemporaryDirectory() as rd:
    FakeBox.instances, scored_calls[:] = [], []
    st, _ = t.one_box(args(quants=["nvfp4", "mxfp8", "none"], set_names=["local"]), rd, "grux-qwen35-4b", "base-qwen35-4b")
    box = FakeBox.instances[-1]
    c = creates(box)
    check("three types: done", st == "done", st)
    check("three types: three creates, in order", len(c) == 3 and [x.split()[2] for x in c] ==
          ["grux-qwen35-4b", "grux-qwen35-4b-mxfp8", "grux-qwen35-4b-bf16"], str(c))
    check("nvfp4 and mxfp8 pass their --quantize", c[0].endswith(" --quantize nvfp4") and c[1].endswith(" --quantize mxfp8"),
          str(c))
    check("none passes no --quantize (Ollama keeps the merge's bf16)", "--quantize" not in c[2], c[2] if c else "")
    check("each build has its own Modelfile from the merged weights",
          all(f"Modelfile.{n}" in x for n, x in zip(["grux-qwen35-4b", "grux-qwen35-4b-mxfp8", "grux-qwen35-4b-bf16"], c))
          and sum("FROM /workspace/out/merged" in x for x in box.cmds if x.startswith("printf")) == 3, str(box.cmds))
    check("a manifest file per build",
          sorted(f for f in os.listdir(rd) if f.startswith("manifest-")) ==
          ["manifest-grux-qwen35-4b-bf16.json", "manifest-grux-qwen35-4b-mxfp8.json", "manifest-grux-qwen35-4b.json"],
          str(os.listdir(rd)))
    check("--sets local scores local alone, for each build, in order",
          scored_calls == [("grux-qwen35-4b", ["local"]), ("grux-qwen35-4b-mxfp8", ["local"]),
                           ("grux-qwen35-4b-bf16", ["local"])], str(scored_calls))
    check("each build is warmed before it is scored",
          [m for _, m in box.client.posts] == ["grux-qwen35-4b", "grux-qwen35-4b-mxfp8", "grux-qwen35-4b-bf16"],
          str(box.client.posts))

with tempfile.TemporaryDirectory() as rd:   # a type Ollama refuses costs its own scores only
    FakeBox.instances, scored_calls[:] = [], []
    FakeBox.fail_on = "--quantize mxfp8"
    st, _ = t.one_box(args(quants=["nvfp4", "mxfp8", "none"], set_names=["local"]), rd, "grux-qwen35-4b", "b")
    FakeBox.fail_on = None
    box = FakeBox.instances[-1]
    c = creates(box)
    check("a refused import ends the run not done, naming it", st == "import grux-qwen35-4b-mxfp8 failed", st)
    check("... the other two builds are still imported and scored",
          len(c) == 3 and scored_calls == [("grux-qwen35-4b", ["local"]), ("grux-qwen35-4b-bf16", ["local"])],
          f"{c} {scored_calls}")
    check("... the refused build is never warmed and has no manifest file",
          "grux-qwen35-4b-mxfp8" not in [m for _, m in box.client.posts]
          and not os.path.exists(os.path.join(rd, "manifest-grux-qwen35-4b-mxfp8.json")), str(box.client.posts))
    check("... each build is scored before the next is imported",
          box.cmds.index(c[1]) > box.cmds.index(c[0]) and len(box.client.posts) == 2, str(box.cmds))

with tempfile.TemporaryDirectory() as rd:   # --pull brings the first type's model, and not when it was refused
    FakeBox.instances, scored_calls[:] = [], []
    pulls = []
    real_pull = t.pull_model
    t.pull_model = lambda box, name, run_dir: pulls.append(name) or "pulled"
    st, _ = t.one_box(args(quants=["mxfp8", "nvfp4"], set_names=["local"], pull=True), rd, "grux-qwen35-4b", "b")
    check("--pull brings the first --quantize type's trained model",
          pulls == ["grux-qwen35-4b-mxfp8"] and json.load(open(os.path.join(rd, "pull.json")))["model"] == "grux-qwen35-4b-mxfp8",
          str(pulls))
    pulls[:] = []
    FakeBox.fail_on = "--quantize mxfp8"
    st, _ = t.one_box(args(quants=["mxfp8", "nvfp4"], set_names=["local"], pull=True), rd, "grux-qwen35-4b", "b")
    FakeBox.fail_on = None
    t.pull_model = real_pull
    check("... and pulls nothing when that type was refused", pulls == [] and st.startswith("import "), f"{pulls} {st}")

with tempfile.TemporaryDirectory() as rd:   # a manifest that cannot be read does not fail a scored run
    FakeBox.instances, scored_calls[:] = [], []
    real_get = FakeBox.get
    FakeBox.get = lambda self, src, dest: (_ for _ in ()).throw(OSError("no such file"))
    st, _ = t.one_box(args(quants=["nvfp4"], set_names=["local"]), rd, "grux-qwen35-4b", "b")
    FakeBox.get = real_get
    check("a manifest that cannot be fetched leaves the run done and scored",
          st == "done" and scored_calls == [("grux-qwen35-4b", ["local"])] and
          not any(f.startswith("manifest-") for f in os.listdir(rd)), f"{st} {scored_calls} {os.listdir(rd)}")


with tempfile.TemporaryDirectory() as rd:   # a manifest that is not JSON is not kept, and no .part is left behind
    FakeBox.instances, scored_calls[:] = [], []
    real_get = FakeBox.get
    FakeBox.get = lambda self, src, dest: open(dest, "w").write("<html>not a manifest")
    st, _ = t.one_box(args(quants=["nvfp4"], set_names=["local"]), rd, "grux-qwen35-4b", "b")
    FakeBox.get = real_get
    check("a manifest that does not parse is not kept, and leaves no .part",
          st == "done" and not any(f.startswith("manifest-") for f in os.listdir(rd)), f"{st} {os.listdir(rd)}")


# main refuses a bad --quantize or --sets before writing a manifest or reaching the meter
def main_rc(*extra):
    rd = tempfile.mkdtemp()
    old = sys.argv
    sys.argv = ["train_run.py", "--run", rd, "--model", "Qwen/Qwen3.5-4B", "--data", __file__] + list(extra)
    real_install = t.lease.install
    t.lease.install = lambda: None
    try:
        t.main()
        rc = 0
    except SystemExit as e:
        rc = e.code
    except Exception as e:   # a refusal that never ran shows up here as a crash further on: a FAIL, not a traceback
        rc = f"raised {type(e).__name__}: {e}"
    finally:
        sys.argv, t.lease.install = old, real_install
    return rc, rd


rc, rd = main_rc("--quantize", "q8_0")
check("main: --quantize q8_0 exits 8", rc == 8, str(rc))
check("... before manifest.json is written", not os.path.exists(os.path.join(rd, "manifest.json")))
rc, rd = main_rc("--sets", "local,bogus")
check("main: an unknown --sets name exits 8 before manifest.json", rc == 8 and not os.path.exists(
    os.path.join(rd, "manifest.json")), str(rc))
seen = []
real_pre = t.preflight_sets
t.preflight_sets = lambda names=None: seen.append(names) or ["stub refusal"]
rc, rd = main_rc("--sets", "local,s1")
t.preflight_sets = real_pre
check("main: the scoring preflight checks only the --sets named, in scoring order",
      seen == [["s1", "local"]] and rc == 4, f"{seen} {rc}")
rc, rd = main_rc("--quantize", "nvfp4,mxfp8", "--sets", "local", "--until", "train")
check("main: good values get past both checks to the meter refusal (no --meter)",
      isinstance(rc, str) and "no spend meter" in rc, str(rc))
mp = os.path.join(rd, "manifest.json")
m = json.load(open(mp)) if os.path.exists(mp) else {}
check("... and the manifest records the types and sets", m.get("quants") == ["nvfp4", "mxfp8"] and m.get("set_names") == ["local"],
      str({k: m.get(k) for k in ("quants", "set_names")}))

print("SELF-TEST " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
