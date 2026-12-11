# Backend Tests

Manual test scripts for debugging and validating backend functionality.

## Test Files

### `test_generation_progress.py`
Tests TTS generation with SSE progress monitoring to identify UX issues where users see download progress even when the model is already cached.

**Usage:**
```bash
cd backend
python tests/test_generation_progress.py
```

**Prerequisites:**
- Server must be running (`python main.py`)
- At least one voice profile must exist

### `test_real_download.py`
Tests real model download with SSE progress monitoring.

**Usage:**
```bash
cd backend
# Delete cache first to force fresh download
rm -rf ~/.cache/huggingface/hub/models--openai--whisper-base
python tests/test_real_download.py
```

**Prerequisites:**
- Server must be running (`python main.py`)

### `test_progress.py`
Unit tests for ProgressManager and HFProgressTracker functionality.

**Usage:**
```bash
cd backend
python tests/test_progress.py
```

### `test_check_progress_state.py`
Debugging script to inspect the internal state of ProgressManager and TaskManager.

**Usage:**
```bash
cd backend
python tests/test_check_progress_state.py
```

### `test_orjson_unreachable.py`
Security guard (fork, 2026-12-11). orjson has four advisories with no fixed release
(PYSEC-2026-4403 to -4406). It is in the venv only because gradio requires it, and the
backend never imports gradio. This automated pytest file keeps it that way. It makes
an AST scan of the backend's own code for `ORJSONResponse`, `orjson`, `gradio`, lhotse's
manifest readers and the qwen-tts demo. It also runs a subprocess with a recording
orjson through the real app: REST and MCP requests with the lifespan running, then the
engine imports, with a temp data dir, Hugging Face offline, and no model loads. It
requires 0 orjson calls and only the two known modules holding orjson (`fastapi.responses`
and `lhotse.serialization`). A planted `ORJSONResponse` route must be recorded, so a blind
tracer fails. The rationale and the triggers to re-open the decision are in the file's
docstring.

**Usage** (about 25 s):
```bash
python -m pytest backend/tests/test_orjson_unreachable.py -v
```

## Notes

These are manual test scripts, not automated unit tests (except `test_orjson_unreachable.py`). They're designed for:
- Debugging progress tracking issues
- Validating SSE event streams
- Monitoring real-time download behavior
- Inspecting internal state during development
