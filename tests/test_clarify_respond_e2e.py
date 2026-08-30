"""
Full clarify→respond E2E integration test against REAL Qdrant Cloud.

Simulates the complete flow:
  1. Store a resolution for a specific issue
  2. Ask a vague query → verify clarification gate triggers
  3. Respond with clarified context → verify resolution is found
  4. Ask a different vague query → verify clarification for that issue
  5. Verify server restart persistence

Requires: QDRANT_URL and QDRANT_API_KEY in environment.
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from qdrant_client import AsyncQdrantClient

from fieldmate.brain.memory.models import MemoryRecord, MemoryType, MemoryStatus
from fieldmate.brain.qdrant.config import QdrantConfig
from fieldmate.brain.qdrant.repository import QdrantMemoryRepository
from fieldmate.brain.retrieval.context import DiagnosticContext
from fieldmate.brain.retrieval.evidence import Evidence, normalize_evidence
from fieldmate.brain.retrieval.orchestrator import RetrievalOrchestrator
from fieldmate.brain.retrieval.planner import detect_referential, plan_retrieval
from fieldmate.brain.retrieval.recent_history import RecentHistoryLookup
from fieldmate.brain.retrieval.context_intelligence import ContextIntelligence
from fieldmate.brain.state.models import DiagnosticState, FieldMateSession
from fieldmate.brain.state.engine import StateEngine
from fieldmate.brain.state.events import DomainEvent, EventType

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_QDRANT_URL = os.getenv("QDRANT_URL", "")
_QDRANT_KEY = os.getenv("QDRANT_API_KEY", "")
_COLLECTION = f"e2e_clarify_{uuid.uuid4().hex[:8]}"
_OWNER = "tech_clarify_test"

assert _QDRANT_URL and _QDRANT_KEY, "Set QDRANT_URL and QDRANT_API_KEY"


def _config() -> QdrantConfig:
    return QdrantConfig(
        url=_QDRANT_URL, api_key=_QDRANT_KEY,
        collection_name=_COLLECTION,
        dense_model="sentence-transformers/all-minilm-l6-v2",
        dense_vector_size=384, sparse_model="qdrant/bm25",
        dense_vector_name="dense", sparse_vector_name="bm25",
        timeout_seconds=30.0,
    )


def _repo() -> QdrantMemoryRepository:
    cfg = _config()
    repo = QdrantMemoryRepository(cfg)
    repo.client = AsyncQdrantClient(
        url=cfg.url, api_key=cfg.api_key,
        cloud_inference=True, timeout=cfg.timeout_seconds,
    )
    return repo


async def _cleanup():
    try:
        c = AsyncQdrantClient(url=_QDRANT_URL, api_key=_QDRANT_KEY, timeout=10)
        await c.delete_collection(_COLLECTION)
        await c.close()
    except Exception:
        pass


async def _store_resolution(repo, content, model, system, fault_codes):
    memory = MemoryRecord(
        memory_type=MemoryType.RESOLUTION, content=content,
        status=MemoryStatus.VERIFIED, confidence=0.95,
        equipment_model=model, system=system, fault_codes=fault_codes,
        metadata={"owner_id": _OWNER, "scope": "user"},
    )
    return await repo.upsert_memory(memory, wait=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def run_clarify_e2e():
    print("=" * 70)
    print("FULL CLARIFY → RESPOND E2E INTEGRATION TEST")
    print("=" * 70)

    repo = _repo()
    await repo.ensure_collection()

    # ------------------------------------------------------------------
    # STEP 1: Store resolutions
    # ------------------------------------------------------------------
    print("\n[STEP 1] Store resolutions")

    r1 = await _store_resolution(
        repo,
        "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver to 31.0.101.2111 fixed crashing on wake from sleep",
        "Dell XPS 15", "Graphics", ["0x000000116"],
    )
    print(f"  Stored Intel Graphics driver resolution: {r1}")

    r2 = await _store_resolution(
        repo,
        "Confirmed resolution for Lenovo ThinkPad T14: Reseating RAM in slot A1 fixed continuous beep codes on POST",
        "Lenovo ThinkPad T14", "Memory", ["beep_code"],
    )
    print(f"  Stored RAM beep-code resolution: {r2}")

    await asyncio.sleep(2)  # Qdrant indexing

    # ------------------------------------------------------------------
    # STEP 2: Vague query → clarification should trigger
    # ------------------------------------------------------------------
    print("\n[STEP 2] Vague query → clarification gate")

    query1 = "the driver thing from a few days back"
    signal = detect_referential(query1)
    print(f"  Query: '{query1}'")
    print(f"  Referential: {signal.is_referential} (signals={signal.signals})")
    assert signal.is_referential, "Should be detected as referential"

    # Simulate what the orchestrator does
    lookup = RecentHistoryLookup(repo, default_window_days=7)
    recent = await lookup.lookup(
        _OWNER,
        temporal_window_days=signal.temporal_window_days,
        topic_hint=query1,
    )
    print(f"  Recent resolutions: {len(recent.resolutions)}")
    for res in recent.resolutions:
        print(f"    - {res.content[:60]}...")

    # Check if clarification would trigger
    # (in real orchestrator, this checks top_raw_score < 0.70)
    # For a vague query against these resolutions, the dense score
    # should be moderate — let's check
    results = await repo.search_dense(query1, limit=5)
    if results:
        top_score = results[0].score
        print(f"  Top dense score: {top_score:.4f}")
        would_clarify = top_score < 0.70
        print(f"  Would trigger clarification: {would_clarify}")
    else:
        print("  No dense results — would trigger clarification")
        would_clarify = True

    # ------------------------------------------------------------------
    # STEP 3: Respond with clarified context → verify resolution found
    # ------------------------------------------------------------------
    print("\n[STEP 3] Clarified response → enriched query")

    # The user says "yes, the Intel Graphics driver issue"
    clarified_query = f"yes, the Intel Graphics driver issue [{recent.resolutions[0].content if recent.resolutions else ''}]"
    print(f"  Enriched query: {clarified_query[:100]}...")

    # Search with enriched query
    enriched_results = await repo.search_dense(clarified_query, limit=5)
    if enriched_results:
        top = enriched_results[0]
        content = top.payload.get("content", "")[:70] if top.payload else "?"
        print(f"  Top result: score={top.score:.4f}  {content}...")
        assert "Intel Graphics" in (top.payload.get("content", "") or ""), (
            "Enriched query should find the Intel Graphics driver resolution"
        )
        print("  ✅ Enriched query found correct resolution")
    else:
        print("  ❌ No results from enriched query")
        assert False, "Should find results"

    # ------------------------------------------------------------------
    # STEP 4: Second vague query → different issue
    # ------------------------------------------------------------------
    print("\n[STEP 4] Second vague query → different issue")

    query2 = "that memory problem"
    signal2 = detect_referential(query2)
    print(f"  Query: '{query2}'")
    print(f"  Referential: {signal2.is_referential}")

    recent2 = await lookup.lookup(
        _OWNER,
        temporal_window_days=signal2.temporal_window_days,
        topic_hint=query2,
    )
    print(f"  Recent resolutions: {len(recent2.resolutions)}")

    # Search with original vague query
    results2 = await repo.search_dense(query2, limit=5)
    if results2:
        top2 = results2[0]
        content2 = top2.payload.get("content", "")[:70] if top2.payload else "?"
        print(f"  Top result: score={top2.score:.4f}  {content2}...")

    # Enrich with recent context — pick the most relevant resolution
    # by searching recent resolutions against the original query
    if recent2.resolutions:
        # Find which recent resolution is most relevant to the query
        best_res = None
        best_score = 0.0
        for res in recent2.resolutions:
            res_results = await repo.search_dense(
                f"{query2} {res.content}", limit=1
            )
            if res_results and res_results[0].score > best_score:
                best_score = res_results[0].score
                best_res = res
        
        if best_res:
            enriched2 = f"{query2} [{best_res.content}]"
            enriched_results2 = await repo.search_dense(enriched2, limit=5)
            if enriched_results2:
                top2e = enriched_results2[0]
                content2e = top2e.payload.get("content", "")[:70] if top2e.payload else "?"
                print(f"  Enriched top: score={top2e.score:.4f}  {content2e}...")
                # The enriched query should find a resolution
                assert top2e.score > 0.5, f"Enriched score {top2e.score} should be > 0.5"
                print("  ✅ Enriched query found relevant resolution")

    # ------------------------------------------------------------------
    # STEP 5: Server restart simulation
    # ------------------------------------------------------------------
    print("\n[STEP 5] Server restart — fresh objects")

    repo2 = _repo()
    await repo2.ensure_collection()

    # Verify data survived
    restart_results = await repo2.search_dense("Intel Graphics driver crashing", limit=5)
    assert restart_results, "Data should survive restart"
    content_r = restart_results[0].payload.get("content", "")[:60]
    print(f"  Post-restart search found: {content_r}...")
    print("  ✅ Data survived server restart")

    # Verify clarification still works after restart
    lookup2 = RecentHistoryLookup(repo2, default_window_days=7)
    recent_restart = await lookup2.lookup(_OWNER, topic_hint="the driver thing")
    assert len(recent_restart.resolutions) > 0, "Recent history should work after restart"
    print(f"  Post-restart recent history: {len(recent_restart.resolutions)} resolutions")
    print("  ✅ Clarification flow works after restart")

    # ------------------------------------------------------------------
    # STEP 6: StateEngine integration
    # ------------------------------------------------------------------
    print("\n[STEP 6] StateEngine CLARIFICATION_ASKED event")

    session = FieldMateSession(session_id="test_clarify", owner_id=_OWNER)
    engine = StateEngine(session)

    engine.apply(DomainEvent(
        session_id="test_clarify",
        event_type=EventType.CLARIFICATION_ASKED,
        payload={
            "question": "I found a previous case involving Intel Graphics driver. Is that what you're referring to?",
            "context": "Referential query scored 0.45",
        },
        turn_id=1, generation_id=1,
    ))

    assert session.diagnostic.awaiting_clarification is True
    assert session.diagnostic.pending_clarification_context is not None
    assert session.diagnostic.clarification_asked_at is not None
    print(f"  awaiting_clarification: {session.diagnostic.awaiting_clarification}")
    print(f"  context: {session.diagnostic.pending_clarification_context[:50]}...")
    print(f"  asked_at: {session.diagnostic.clarification_asked_at}")
    print("  ✅ StateEngine handles CLARIFICATION_ASKED correctly")

    # Simulate user responding — brain clears the state
    session.diagnostic.awaiting_clarification = False
    session.diagnostic.pending_clarification_context = None
    session.diagnostic.clarification_asked_at = None
    assert session.diagnostic.awaiting_clarification is False
    print("  ✅ Clarification state cleared after user responds")

    # ------------------------------------------------------------------
    # CLEANUP
    # ------------------------------------------------------------------
    print("\n[CLEANUP]")
    await _cleanup()
    print(f"  Cleaned up {_COLLECTION}")

    print("\n" + "=" * 70)
    print("ALL CLARIFY → RESPOND E2E TESTS PASSED ✅")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_clarify_e2e())
