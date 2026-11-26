"""Build the frozen F1x harness outside the repo: copy dfranzen's ARC3-Inference at the pinned
submodule commit, then apply the F1x notebook's B1 overlay and F1 sandbox preload with the same
hash checks as notebook cells 6 and 7. (REAP448 and the SGLang serving cell are model-specific and
not used: each 27B model is served by vLLM instead.) Usage: build_harness.py <dest>"""
import os
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Path to dfranzen's ARC3-Inference checkout at the pinned commit (see README, "ARC-AGI-3 runs").
SRC = Path(os.environ.get("ARC3_INFERENCE_SRC", "ARC3-Inference"))
dest = Path(sys.argv[1])
if dest.exists():
    shutil.rmtree(dest)
shutil.copytree(SRC, dest, ignore=shutil.ignore_patterns(".venv", "__pycache__"))

files = json.load(open(HERE / "b1_overlay.json"))
for rel, item in files.items():
    h = hashlib.sha256((dest / rel).read_bytes()).hexdigest()
    if h not in (item["before"], item["after"]):
        raise RuntimeError("Unexpected donor source: " + rel)
for rel, item in files.items():
    (dest / rel).write_text(item["source"], encoding="utf-8")
    assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == item["after"]
print("M2 B1 installed")

p = dest / "inference/agent/python_tool_sandbox.py"
old = p.read_bytes()
assert hashlib.sha256(old).hexdigest() == "60de767261fe994ecc73853c6f9b232b303bcacb5cf24aa6364ce304f3795403"
new = old.replace(b'        runtime_globals["__builtins__"]["__import__"] = _safe_import\n',
                  b'        runtime_globals["__builtins__"]["__import__"] = _safe_import\n'
                  b'        # F1: preload allowed stdlib modules; a forgotten import cost a whole snippet (~8 per 25-game run).\n'
                  b"        for _f1_module in ('bisect', 'collections', 'copy', 'functools', 'heapq', 'itertools', 'json', 'math', 'statistics'):\n"
                  b'            runtime_globals[_f1_module] = _safe_import(_f1_module)\n', 1)
assert hashlib.sha256(new).hexdigest() == "e8aca9b9fe3c80f8706ca3d19130cb3da6683b67b6da18bf22109a2d766895a2"
p.write_bytes(new)
print("M2 F1 installed")
