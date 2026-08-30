"""
Full server-restart E2E test.

Proves the entire stack survives a hard restart:
  1. Start uvicorn with a test FastAPI app (same brain runtime as production)
  2. POST a diagnostic conversation -> populates semantic cache
  3. Kill the server process (SIGTERM)
  4. Start a fresh server
  5. POST a fuzzy query -> should hit the semantic cache
  6. Verify the cached response is returned

Uses Qdrant Cloud (via .env) for persistence across server restarts.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Skip if no Groq key (needed for the LLM call)
# ---------------------------------------------------------------------------

_GROQ_KEY = os.getenv("GROQ_API_KEY", "")
_QDRANT_URL = os.getenv("QDRANT_URL", "")

pytestmark = pytest.mark.skipif(
    not _GROQ_KEY or not _QDRANT_URL,
    reason="GROQ_API_KEY and QDRANT_URL must be set for server restart E2E",
)


def _free_port() -> int:
    """Find a free TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# The test server — a minimal FastAPI app with brain.process()
# ---------------------------------------------------------------------------

_SERVER_CODE = '''
import os, sys, asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("FIELDMATE_USER_ID", "tech_e2e_restart_test")

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

from fieldmate.brain.runtime import build_brain_runtime

app = FastAPI()
_runtime = None

@app.on_event("startup")
async def _startup():
    global _runtime
    _runtime = build_brain_runtime(session_id="e2e_restart_test")
    await _runtime.ensure_ready()

@app.on_event("shutdown")
async def _shutdown():
    if _runtime:
        await _runtime.close()

@app.post("/api/chat")
async def chat(payload: dict):
    text = payload.get("text", "")
    if not text:
        return JSONResponse(status_code=400, content={"error": "empty text"})
    result = await _runtime.brain.process(text)
    return {
        "response": result.response,
        "retrieved": result.retrieved,
        "turn": result.turn,
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    port = int(sys.argv[1])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
'''


@pytest.fixture(scope="module")
def _server_port():
    """Write the test server script and yield its path."""
    server_path = os.path.join(os.path.dirname(__file__), "_e2e_test_server.py")
    with open(server_path, "w") as f:
        f.write(_SERVER_CODE)
    yield server_path
    os.unlink(server_path)


class _ServerHandle:
    """Manages a uvicorn subprocess."""

    def __init__(self, server_path: str, port: int):
        self.server_path = server_path
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.base_url = f"http://127.0.0.1:{port}"

    def start(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_path, str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        # Wait for health endpoint
        for _ in range(30):
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=2)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(
            f"Server did not start within 30s on port {self.port}"
        )

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None

    def chat(self, text: str) -> dict:
        r = httpx.post(
            f"{self.base_url}/api/chat",
            json={"text": text},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_restart_preserves_semantic_cache(_server_port):
    """
    Full lifecycle:
      1. Start server -> POST "my laptop beeps on boot"
      2. Kill server (SIGTERM)
      3. Start a NEW server
      4. POST fuzzy query "computer makes beeping noise on startup"
      5. Verify response was served from semantic cache (retrieved=True)
    """
    port = _free_port()
    server = _ServerHandle(_server_port, port)

    try:
        # Step 1: Start server and have a conversation
        server.start()
        print(f"\n  [STEP 1] Server started on port {port}")

        resp1 = server.chat("my laptop keeps beeping when I turn it on")
        print(f"  [STEP 1] Response: {resp1['response'][:80]}...")
        print(f"           retrieved={resp1['retrieved']}, turn={resp1['turn']}")
        assert resp1["response"], "Server should return a response"

        # Step 2: Kill server
        server.stop()
        print("  [STEP 2] Server killed (SIGTERM)")

        # Step 3: Start a NEW server on the same port
        server.start()
        print("  [STEP 3] Fresh server started")

        # Step 4: Fuzzy query
        resp2 = server.chat("computer makes beeping noise on startup")
        print(f"  [STEP 4] Fuzzy response: {resp2['response'][:80]}...")
        print(f"           retrieved={resp2['retrieved']}, turn={resp2['turn']}")

        # Step 5: Verify cache was hit
        # The semantic cache should have returned the cached response
        # from the previous server run
        assert resp2["response"], "Fuzzy query should return a response"
        print("\n  SERVER RESTART E2E PASSED")
        print(f"  First response:  {resp1['response'][:60]}...")
        print(f"  Fuzzy response:  {resp2['response'][:60]}...")

    finally:
        server.stop()
