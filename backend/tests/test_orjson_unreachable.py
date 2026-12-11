"""
Guard: nothing the backend receives ever reaches orjson.

orjson has four advisories with NO fixed release (PYSEC-2026-4403 to -4406;
Trail of Bits, 2026-12-10: every release from at least 3.10.6 to 3.13.0, so do
not downgrade). ``orjson.dumps()`` of attacker-shaped data can overflow the
heap, and ``orjson.loads()`` of attacker JSON poisons a key cache that rewrites
what LATER ``loads`` calls return in the same process.

orjson is in this venv only because gradio requires it, and gradio arrives with
qwen-tts and chatterbox-tts. voicebox never imports gradio (only
``qwen_tts/cli/demo.py``, a separate demo program, does).

Decision (2026-12-11): keep it, because nothing here feeds it. Measured with a
recording orjson on the laptop: importing the app, REST requests (200s, and 422s
for collision-shaped and malformed JSON), MCP JSON-RPC with the lifespan running,
importing every engine library, and Kokoro's text front-end all made 0 orjson
calls. FastAPI and Starlette parse and render JSON with the stdlib; FastAPI keeps
a reference only for ``ORJSONResponse``, which voicebox never uses; lhotse
(through zipvoice) keeps one for its JSONL manifest reader, which LuxTTS
inference never calls.

This file keeps that true:

- ``test_backend_code_never_reaches_orjson``: an AST scan of the backend's own
  code (not the venv, not tests) for ``ORJSONResponse``, ``import orjson``,
  ``import gradio``, lhotse's manifest readers, and the qwen-tts demo.
- ``test_ast_rule_flags_planted_uses``: the scan flags each planted snippet and
  passes a GOOD control (prose and the stdlib ``json``).
- ``test_runtime_no_orjson_calls``: a subprocess whose ``orjson`` is a recording
  proxy installed before anything imports it runs the real app (temp data dir,
  Hugging Face offline, the CUDA-update background task replaced by a no-op),
  REST and MCP requests, and the engine imports. It requires 0 calls, only the two
  known modules holding orjson, and no gradio. The probe ends with a PLANTED route
  that uses ``ORJSONResponse``: that call MUST be recorded, so a blind tracer
  fails instead of passing.

Re-open the decision when orjson ships a fixed release, gradio stops requiring
it, anything in the backend needs gradio or lhotse manifests, or this test fails
because a new module holds orjson (read what it parses before adding it to
``ALLOWED_HOLDERS``). The weekly vulnerability scan keeps listing the four for
``backend/requirements.txt`` until then; how to read them:
RepoVulnerabilitiesScanReport ``REMEDIATION_RUNBOOK.md``, section 2, "No-fix
advisory kept on purpose".
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent

# Modules allowed to hold a reference to orjson after the probe (read 2026-12-11):
# FastAPI binds it for ORJSONResponse only; lhotse binds it for decode_json_line,
# its JSONL manifest reader. Neither is on a request path.
ALLOWED_HOLDERS = {"fastapi.responses", "lhotse.serialization"}

_BANNED_MODULES = ("orjson", "gradio", "lhotse.serialization", "lhotse.lazy", "lhotse.shar",
                   "qwen_tts.cli")
_BANNED_NAMES = {"ORJSONResponse", "load_manifest", "load_manifest_lazy", "load_jsonl",
                 "from_jsonl", "from_jsonl_lazy", "decode_json_line"}
_SKIP_DIRS = {"venv", "tests", "__pycache__", "build", "dist"}


def orjson_reach(text: str) -> list[str]:
    """Imports and names in ``text`` that could hand request data to orjson.
    AST only, so prose that names them is fine."""
    def banned(mod: str) -> bool:
        return any(mod == b or mod.startswith(b + ".") for b in _BANNED_MODULES)

    hits = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            hits += ["import " + a.name for a in node.names if banned(a.name)]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if banned(mod):
                hits.append("from %s import" % mod)
            hits += ["from %s import %s" % (mod, a.name) for a in node.names
                     if banned("%s.%s" % (mod, a.name)) or a.name in _BANNED_NAMES]
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            hits.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in _BANNED_NAMES:
            hits.append("." + node.attr)
    return hits


def _backend_sources():
    """The backend's own .py files; skipped folders are pruned, never walked (venv is huge)."""
    for root, dirs, files in os.walk(BACKEND):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            if name.endswith(".py"):
                path = Path(root) / name
                yield path.relative_to(BACKEND), path


def test_backend_code_never_reaches_orjson():
    files = list(_backend_sources())
    assert len(files) > 50, "scanned only %d files: the walk is broken" % len(files)
    problems = []
    for rel, path in files:
        problems += ["%s: %s" % (rel.as_posix(), h)
                     for h in orjson_reach(path.read_text(encoding="utf-8"))]
    assert problems == []


@pytest.mark.parametrize("snippet", [
    "from fastapi.responses import ORJSONResponse\n",
    "from fastapi import FastAPI\napp = FastAPI(default_response_class=responses.ORJSONResponse)\n",
    "import orjson\n",
    "import gradio as gr\n",
    "from gradio import Blocks\n",
    "from lhotse import load_manifest\n",
    "from lhotse.serialization import decode_json_line\n",
    "def f(p):\n    return CutSet.from_jsonl_lazy(p)\n",
    "from qwen_tts.cli import demo\n",
])
def test_ast_rule_flags_planted_uses(snippet):
    assert orjson_reach(snippet), "rule missed: %r" % snippet


def test_ast_rule_good_control():
    good = ('"""We never use ORJSONResponse, orjson, gradio or load_manifest."""\n'
            "import json\nX = json.loads('{}')\nHIDDEN = ['qwen_tts.cli']\n")
    assert orjson_reach(good) == []


_PROBE = r'''
import importlib, json, os, sys, traceback, types

REPO, DATA, OUT = sys.argv[1:4]
import orjson as _REAL
CALLS, PHASE = [], ["start"]

def _wrap(name):
    fn = getattr(_REAL, name)
    def traced(*a, **k):
        fr = traceback.extract_stack(limit=2)[0]
        f = fr.filename.replace("\\", "/")
        CALLS.append({"phase": PHASE[0], "fn": name,
                      "site": "/".join(f.split("/")[-2:]) + ":" + fr.name})
        return fn(*a, **k)
    return traced

P = types.ModuleType("orjson")
for k in dir(_REAL):
    if not k.startswith("__"):
        setattr(P, k, getattr(_REAL, k))
P.loads, P.dumps, P.__version__ = _wrap("loads"), _wrap("dumps"), _REAL.__version__
# find_spec("orjson") reads __spec__ (lhotse's is_module_available does): keep it.
P.__spec__, P.__file__ = _REAL.__spec__, _REAL.__file__
sys.modules["orjson"] = P

os.chdir(DATA)
sys.path.insert(0, REPO)
out = {"status": {}, "engines": {}}

PHASE[0] = "app"
from backend import config, database
config.set_data_dir(os.path.join(DATA, "data"))
database.init_db()
from backend.app import app
import backend.services.cuda as cuda

async def _no_cuda_check():
    return None
cuda.check_and_update_cuda_binary = _no_cuda_check      # may download from GitHub

from starlette.testclient import TestClient
COLLIDE = {"admin": False, "group:tkim2bobgfja6gmln7n": True}
ACC = {"accept": "application/json, text/event-stream"}
with TestClient(app) as c:
    PHASE[0] = "rest"
    out["status"]["GET /health"] = c.get("/health").status_code
    out["status"]["GET /profiles"] = c.get("/profiles").status_code
    out["status"]["POST /profiles collide"] = c.post("/profiles", json=COLLIDE).status_code
    out["status"]["POST /generate collide"] = c.post("/generate", json=COLLIDE).status_code
    out["status"]["POST /profiles malformed"] = c.post(
        "/profiles", content=b'{"name": ', headers={"content-type": "application/json"}).status_code
    PHASE[0] = "mcp"
    r = c.post("/mcp/", headers=ACC, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "guard", "version": "0"}, **COLLIDE}})
    out["status"]["MCP initialize"] = r.status_code
    h = dict(ACC, **({"mcp-session-id": r.headers["mcp-session-id"]}
                     if "mcp-session-id" in r.headers else {}))
    c.post("/mcp/", headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    out["status"]["MCP tools/list"] = c.post(
        "/mcp/", headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).status_code

PHASE[0] = "engines"
for mod in ("qwen_tts", "chatterbox.mtl_tts", "chatterbox.tts_turbo", "zipvoice.luxvoice", "kokoro"):
    try:
        importlib.import_module(mod)
        out["engines"][mod] = "ok"
    except Exception as e:
        out["engines"][mod] = "%s: %s" % (type(e).__name__, str(e)[:120])

out["holders"] = sorted(
    n for n, m in list(sys.modules.items())
    if m is not None and n not in ("orjson", "__main__", "__mp_main__")
    and any(v is P or v is P.loads or v is P.dumps for v in list(getattr(m, "__dict__", {}).values())))
out["gradio_loaded"] = "gradio" in sys.modules
out["real_calls"] = list(CALLS)

# PLANTED: a route that renders with ORJSONResponse. Its dumps call MUST be seen.
PHASE[0] = "plant"
from fastapi.responses import ORJSONResponse
app.add_api_route("/__orjson_plant", lambda: {"planted": True}, response_class=ORJSONResponse)
out["status"]["GET /__orjson_plant"] = TestClient(app).get("/__orjson_plant").status_code
out["plant_calls"] = [x for x in CALLS if x["phase"] == "plant"]
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
'''


def test_runtime_no_orjson_calls(tmp_path):
    pytest.importorskip("orjson")      # nothing to guard where orjson is absent
    probe = tmp_path / "orjson_probe.py"
    probe.write_text(_PROBE, encoding="utf-8")
    data, out = tmp_path / "run", tmp_path / "result.json"
    data.mkdir()
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    p = subprocess.run([sys.executable, "-X", "utf8", str(probe), str(REPO), str(data), str(out)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=900, env=env, cwd=str(data))
    assert p.returncode == 0 and out.exists(), "probe crashed (rc=%s): %s" % (
        p.returncode, (p.stderr or "")[-1500:])
    res = json.loads(out.read_text(encoding="utf-8"))

    # The probe exercised the paths it claims to (a 500 everywhere would prove nothing).
    want = {"GET /health": 200, "GET /profiles": 200, "POST /profiles collide": 422,
            "POST /generate collide": 422, "POST /profiles malformed": 422,
            "MCP initialize": 200, "MCP tools/list": 200, "GET /__orjson_plant": 200}
    assert {k: res["status"].get(k) for k in want} == want

    # The tracer is live: the planted ORJSONResponse route was recorded.
    assert any(c["fn"] == "dumps" and c["site"].startswith("fastapi/responses.py")
               for c in res["plant_calls"]), "tracer BLIND: planted ORJSONResponse not seen"

    assert res["real_calls"] == [], "orjson called on a real path: %s" % res["real_calls"]
    assert not res["gradio_loaded"], "gradio was imported (its routes use orjson)"
    assert set(res["holders"]) <= ALLOWED_HOLDERS, "new orjson holder(s): %s (engines: %s)" % (
        sorted(set(res["holders"]) - ALLOWED_HOLDERS), res["engines"])
