import subprocess
import sys
import os
import asyncio
import uvicorn
from collections import OrderedDict
from typing import Any
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from livekit import api
from fastapi.middleware.cors import CORSMiddleware

from fieldmate.brain.runtime import build_brain_runtime

load_dotenv()

app = FastAPI(title="FieldMate Diagnostic Backend")

# CORS: the HUD does not use credentialed requests, so keep the
# policy simple and spec-valid. Restrict origins via
# FIELDMATE_CORS_ORIGINS (comma-separated) when deploying.
_cors_origins = [
    origin.strip()
    for origin in os.getenv("FIELDMATE_CORS_ORIGINS", "*").split(",")
    if origin.strip()
] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active session Brain registry for multimodal inspections.
# Bounded: least-recently-created runtimes are closed and evicted.
active_runtimes: "OrderedDict[str, Any]" = OrderedDict()
_runtimes_lock = asyncio.Lock()
MAX_ACTIVE_RUNTIMES = int(
    os.getenv("FIELDMATE_MAX_SESSION_RUNTIMES", "32")
)

# Rooms this process has already dispatched the agent worker to.
_dispatched_rooms: set[str] = set()


async def _get_runtime(session_id: str) -> Any:
    """Get or create (and bootstrap) the BrainRuntime for one session."""
    async with _runtimes_lock:
        runtime = active_runtimes.get(session_id)
        if runtime is None:
            runtime = build_brain_runtime(session_id=session_id)
            try:
                await runtime.ensure_ready()
            except Exception as e:
                print(f"Qdrant bootstrap notice: {e}")
            active_runtimes[session_id] = runtime

            while len(active_runtimes) > MAX_ACTIVE_RUNTIMES:
                _, evicted = active_runtimes.popitem(last=False)
                try:
                    await evicted.close()
                except Exception as e:
                    print(f"Evicted runtime close notice: {e}")
        return runtime


@app.on_event("shutdown")
async def _close_all_runtimes() -> None:
    """Close every live BrainRuntime on server shutdown."""
    for _, runtime in list(active_runtimes.items()):
        try:
            await runtime.close()
        except Exception:
            pass
    active_runtimes.clear()


# Generate LiveKit Token & Dispatch Agent
@app.get("/api/token")
async def get_token(room: str | None = None, username: str | None = None):
    if not room:
        room = os.getenv("FIELDMATE_ROOM_NAME", "fieldmate_dev_room")

    # Identity is configured server-side. Accepting arbitrary client
    # usernames would let anyone read another user's semantic-cache
    # partition, so honor the query parameter only behind an
    # explicit opt-in flag.
    if (
        os.getenv("FIELDMATE_ALLOW_CLIENT_USERNAME", "false").lower() == "true"
        and username
    ):
        identity = username
    else:
        identity = os.getenv("FIELDMATE_USER_ID", "tech_john_doe")

    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    url = os.getenv("LIVEKIT_URL")
    
    if not api_key or not api_secret or not url:
        return JSONResponse(status_code=500, content={"error": "LiveKit environment variables not found."})
        
    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
            )
        )
    ).to_jwt()

    # Ensure fieldmate agent worker is dispatched to the room
    # (at most once per room per process).
    if room not in _dispatched_rooms:
        lkapi = None
        try:
            lkapi = api.LiveKitAPI(url, api_key, api_secret)
            await lkapi.agent_dispatch.create_dispatch(
                api.CreateAgentDispatchRequest(
                    agent_name="fieldmate",
                    room=room,
                )
            )
            _dispatched_rooms.add(room)
        except Exception as e:
            print(f"Agent dispatch status: {e}")
        finally:
            if lkapi is not None:
                try:
                    await lkapi.aclose()
                except Exception:
                    pass

    return {"token": token, "url": url, "room": room}


# Multimodal Hardware Inspection Endpoint
@app.post("/api/inspect")
async def inspect_hardware(
    image: UploadFile = File(...),
    session_id: str = Form("fieldmate_dev_room"),
    user_utterance: str | None = Form(None),
):
    try:
        image_bytes = await image.read()
        if not image_bytes:
            return JSONResponse(status_code=400, content={"error": "Empty image provided."})

        runtime = await _get_runtime(session_id)
        result = await runtime.brain.process_image(
            image_bytes=image_bytes,
            user_utterance=user_utterance,
        )

        decision = result.decision

        # Check if clarification came from the retrieval
        # confidence gate (referential query with low score).
        retrieval_clarification = False
        if decision is None and result.response:
            # Brain returns clarification as response with
            # decision=None when the confidence gate fires.
            retrieval_clarification = True

        return {
            "response": result.response,
            "hypothesis": decision.hypothesis if decision else None,
            "confidence": decision.confidence if decision else 0.0,
            "next_action": decision.next_action if decision else None,
            "clarification_needed": (
                (decision.clarification_needed if decision else False)
                or retrieval_clarification
            ),
            "clarification_question": (
                (decision.clarification_question if decision else None)
                or (result.response if retrieval_clarification else None)
            ),
            "retrieval_clarification": retrieval_clarification,
            "turn": result.turn,
            "generation": result.generation,
        }
    except Exception as exc:
        print(f"Inspection error: {exc}")
        return JSONResponse(status_code=500, content={"error": str(exc)})


# Serve static frontend files
frontend_dist = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="static")
else:
    @app.get("/")
    def no_frontend():
        return {"error": "Frontend build not found. Please run 'npm run build' in the frontend directory."}

if __name__ == "__main__":
    print("Starting FieldMate Voice Agent Worker in the background...")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
    agent_proc = subprocess.Popen([sys.executable, "-m", "fieldmate.voice_agent", "dev"], env=env)
    
    try:
        print("Starting FastAPI Web Server on port 8000...")
        uvicorn.run(app, host="0.0.0.0", port=8000)
    finally:
        print("Shutting down agent worker...")
        agent_proc.terminate()
        agent_proc.wait()
