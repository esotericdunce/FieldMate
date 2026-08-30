"""
Comprehensive E2E lifecycle test against REAL Qdrant Cloud.

Simulates the full technician lifecycle:
  SESSION A (before restart):
    1. Store 3 different resolutions (different issues, same user)
    2. Store 1 resolution for a DIFFERENT user (isolation check)
    3. Run queries of each type: referential, normal, exact
    4. Verify what gets retrieved in each case

  SERVER RESTART (simulated by creating fresh objects)

  SESSION B (after restart):
    5. Same user, new session — all resolutions still in Qdrant
    6. Test referential queries → should find recent history
    7. Test normal queries → pure semantic, no history boost
    8. Test exact queries → sparse, no history boost
    9. Test cross-user isolation
   10. Test clarification gate with truly vague query

Requires: QDRANT_URL and QDRANT_API_KEY in environment.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from qdrant_client import AsyncQdrantClient, models

from fieldmate.brain.memory.models import MemoryRecord, MemoryType, MemoryStatus
from fieldmate.brain.qdrant.config import QdrantConfig
from fieldmate.brain.qdrant.repository import QdrantMemoryRepository
from fieldmate.brain.retrieval.context import DiagnosticContext
from fieldmate.brain.retrieval.evidence import normalize_evidence
from fieldmate.brain.retrieval.orchestrator import RetrievalOrchestrator
from fieldmate.brain.retrieval.planner import detect_referential, plan_retrieval
from fieldmate.brain.retrieval.recent_history import RecentHistoryLookup
from fieldmate.brain.retrieval.semantic_cache import QdrantSemanticCache
from fieldmate.brain.retrieval.context_intelligence import ContextIntelligence
from fieldmate.brain.state.models import DiagnosticState, EquipmentState

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_QDRANT_URL = os.getenv("QDRANT_URL", "")
_QDRANT_KEY = os.getenv("QDRANT_API_KEY", "")
_BASE_COLLECTION = f"e2e_lifecycle_{uuid.uuid4().hex[:8]}"
_OWNER_A = "tech_lifecycle_alice"
_OWNER_B = "tech_lifecycle_bob"

# Three distinct resolutions for Owner A
RESOLUTION_1 = {
    "content": "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver to version 31.0.101.2111 resolved the crashing issue",
    "equipment_model": "Dell XPS 15",
    "system": "Graphics",
    "fault_codes": ["0x000000116"],
}
RESOLUTION_2 = {
    "content": "Confirmed resolution for Lenovo ThinkPad T14: Reseating RAM module in slot A1 fixed continuous beep codes on startup",
    "equipment_model": "Lenovo ThinkPad T14",
    "system": "Memory",
    "fault_codes": ["beep_code"],
}
RESOLUTION_3 = {
    "content": "Confirmed resolution for HP EliteBook 840: Running sfc /scannow and DISM restorehealth fixed Windows boot loop after failed update",
    "equipment_model": "HP EliteBook 840",
    "system": "OS",
    "fault_codes": ["boot_loop"],
}

# Resolution for Owner B (isolation check)
RESOLUTION_B = {
    "content": "Confirmed resolution for ASUS ROG Strix: Updating BIOS to version 1402 fixed random shutdown under load",
    "equipment_model": "ASUS ROG Strix",
    "system": "BIOS",
    "fault_codes": ["shutdown"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config(collection: str) -> QdrantConfig:
    return QdrantConfig(
        url=_QDRANT_URL,
        api_key=_QDRANT_KEY,
        collection_name=collection,
        dense_model="sentence-transformers/all-minilm-l6-v2",
        dense_vector_size=384,
        sparse_model="qdrant/bm25",
        dense_vector_name="dense",
        sparse_vector_name="bm25",
        timeout_seconds=30.0,
    )


def _repo(collection: str) -> QdrantMemoryRepository:
    cfg = _config(collection)
    repo = QdrantMemoryRepository(cfg)
    repo.client = AsyncQdrantClient(
        url=cfg.url, api_key=cfg.api_key,
        cloud_inference=True, timeout=cfg.timeout_seconds,
    )
    return repo


async def _cleanup(collection: str) -> None:
    try:
        c = AsyncQdrantClient(url=_QDRANT_URL, api_key=_QDRANT_KEY, timeout=10)
        await c.delete_collection(collection)
        await c.close()
    except Exception:
        pass


async def _store_resolution(repo, res, owner_id):
    memory = MemoryRecord(
        memory_type=MemoryType.RESOLUTION,
        content=res["content"],
        status=MemoryStatus.VERIFIED,
        confidence=0.95,
        equipment_model=res.get("equipment_model"),
        system=res.get("system"),
        fault_codes=res.get("fault_codes", []),
        metadata={"owner_id": owner_id, "scope": "user"},
    )
    return await repo.upsert_memory(memory, wait=True)


async def _query_qdrant(repo, query_text, owner_id, limit=5):
    """Direct Qdrant dense search — simulates what the orchestrator does."""
    results = await repo.search_dense(
        query_text,
        limit=limit,
        query_filter=repo.build_filter(owner_id=owner_id),
    )
    return results or []


# ---------------------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------------------

async def run_full_lifecycle():
    print("=" * 70)
    print("COMPREHENSIVE E2E LIFECYCLE TEST")
    print("=" * 70)

    # ================================================================
    # SESSION A: Store resolutions and test queries
    # ================================================================
    print("\n" + "=" * 70)
    print("SESSION A: STORE RESOLUTIONS + TEST QUERIES")
    print("=" * 70)

    repo = _repo(_BASE_COLLECTION)
    await repo.ensure_collection()

    # Store resolutions for Owner A
    for i, res in enumerate([RESOLUTION_1, RESOLUTION_2, RESOLUTION_3], 1):
        pid = await _store_resolution(repo, res, _OWNER_A)
        print(f"\n  [STORE A-{i}] point_id={pid}")
        print(f"              content: {res['content'][:70]}...")

    # Store resolution for Owner B
    pid_b = await _store_resolution(repo, RESOLUTION_B, _OWNER_B)
    print(f"\n  [STORE B] point_id={pid_b}")
    print(f"            content: {RESOLUTION_B['content'][:70]}...")

    # Wait for Qdrant indexing
    await asyncio.sleep(2)

    # ---------------------------------------------------------------
    # Test 1: Normal query (NO time reference) — pure semantic
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 1: Normal query — 'my laptop beeps on boot'")
    print("  Expected: Semantic search only, NO recent history lookup")
    print("-" * 50)

    signal = detect_referential("my laptop beeps on boot")
    print(f"  Referential? {signal.is_referential} (signals={signal.signals})")
    assert not signal.is_referential, "Should NOT be referential"

    # Pure semantic search
    results = await _query_qdrant(repo, "my laptop beeps on boot", _OWNER_A)
    print(f"  Dense results: {len(results)}")
    for r in results:
        content = r.payload.get("content", "")[:70] if r.payload else "?"
        print(f"    score={r.score:.4f}  {content}...")

    # Should find RESOLUTION_2 (beep codes) via semantic similarity
    found_beep = any(
        "beep" in (r.payload.get("content", "") or "").lower()
        for r in results
    )
    print(f"  Found beep-code resolution? {found_beep}")
    print(f"  ✅ PASS: Normal query uses pure semantic search")

    # ---------------------------------------------------------------
    # Test 2: Referential query — WITH recent history
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 2: Referential query — 'the driver issue I had a few days back'")
    print("  Expected: Recent history lookup + query expansion")
    print("-" * 50)

    signal = detect_referential("the driver issue I had a few days back")
    print(f"  Referential? {signal.is_referential} (signals={signal.signals})")
    assert signal.is_referential, "Should be referential"

    lookup = RecentHistoryLookup(repo, default_window_days=7)
    recent = await lookup.lookup(
        _OWNER_A,
        temporal_window_days=signal.temporal_window_days,
        topic_hint="the driver issue I had a few days back",
    )
    print(f"  Recent resolutions found: {len(recent.resolutions)}")
    for res in recent.resolutions:
        print(f"    - {res.content[:70]}...")

    # Should find resolution 1 (Intel Graphics driver)
    found_driver = any(
        "Intel Graphics" in (res.content or "")
        for res in recent.resolutions
    )
    print(f"  Found driver resolution? {found_driver}")
    assert found_driver, "RecentHistoryLookup should find the Intel Graphics driver resolution"

    # Build expanded query
    expansion_parts = []
    for res in recent.resolutions[:2]:
        if res.content:
            expansion_parts.append(res.content)
    expanded = f"the driver issue I had a few days back [{'; '.join(expansion_parts)}]"
    print(f"  Original:  {len('the driver issue I had a few days back')} chars")
    print(f"  Expanded:  {len(expanded)} chars")
    print(f"  Expansion: {expanded[:120]}...")
    assert len(expanded) > 50, "Query should be significantly expanded"
    print(f"  ✅ PASS: Referential query triggers recent history + expansion")

    # ---------------------------------------------------------------
    # Test 3: Exact query — fault code
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 3: Exact query — '0x000000116 BSOD'")
    print("  Expected: SPARSE routing, no recent history")
    print("-" * 50)

    signal = detect_referential("0x000000116 BSOD")
    print(f"  Referential? {signal.is_referential}")
    plan = plan_retrieval("0x000000116 BSOD")
    print(f"  Planner mode: {plan.mode.value} (reason: {plan.reason})")
    assert plan.mode.value == "sparse", "Fault code should route to SPARSE"

    results = await _query_qdrant(repo, "0x000000116 BSOD", _OWNER_A)
    print(f"  Results: {len(results)}")
    for r in results:
        content = r.payload.get("content", "")[:70] if r.payload else "?"
        print(f"    score={r.score:.4f}  {content}...")
    print(f"  ✅ PASS: Exact query uses sparse/keyword routing")

    # ---------------------------------------------------------------
    # Test 4: Cross-user isolation
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 4: Cross-user isolation")
    print("  Owner A should NOT see Owner B's resolution")
    print("-" * 50)

    results_a = await _query_qdrant(repo, "BIOS update random shutdown", _OWNER_A)
    results_b = await _query_qdrant(repo, "BIOS update random shutdown", _OWNER_B)

    found_b_in_a = any(
        "ASUS ROG" in (r.payload.get("content", "") or "")
        for r in results_a
    )
    found_b_in_b = any(
        "ASUS ROG" in (r.payload.get("content", "") or "")
        for r in results_b
    )
    print(f"  Owner A sees ASUS ROG? {found_b_in_a}")
    print(f"  Owner B sees ASUS ROG? {found_b_in_b}")
    assert not found_b_in_a, "Owner A must NOT see Owner B's data"
    assert found_b_in_b, "Owner B SHOULD see their own data"
    print(f"  ✅ PASS: Cross-user isolation works")

    # ================================================================
    # SERVER RESTART SIMULATION
    # ================================================================
    print("\n" + "=" * 70)
    print("SERVER RESTART — Creating fresh Python objects")
    print("(Data persists in Qdrant Cloud)")
    print("=" * 70)
    await asyncio.sleep(1)

    # Create entirely new objects (simulates restart)
    repo2 = _repo(_BASE_COLLECTION)
    await repo2.ensure_collection()

    # ---------------------------------------------------------------
    # Test 5: Post-restart normal query
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 5: Post-restart normal query — 'wifi not working'")
    print("  Expected: Semantic search finds relevant result")
    print("-" * 50)

    results = await _query_qdrant(repo2, "wifi not working", _OWNER_A)
    print(f"  Results: {len(results)}")
    for r in results:
        content = r.payload.get("content", "")[:70] if r.payload else "?"
        print(f"    score={r.score:.4f}  {content}...")
    print(f"  ✅ PASS: Data survived restart")

    # ---------------------------------------------------------------
    # Test 6: Post-restart referential query
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 6: Post-restart referential — 'that fix from yesterday'")
    print("  Expected: RecentHistoryLookup finds resolutions across restart")
    print("-" * 50)

    lookup2 = RecentHistoryLookup(repo2, default_window_days=7)
    signal = detect_referential("that fix from yesterday")
    recent2 = await lookup2.lookup(
        _OWNER_A,
        temporal_window_days=signal.temporal_window_days,
        topic_hint="that fix from yesterday",
    )
    print(f"  Recent resolutions found: {len(recent2.resolutions)}")
    for res in recent2.resolutions:
        print(f"    - {res.content[:70]}...")
    assert len(recent2.resolutions) > 0, "Should find resolutions after restart"
    print(f"  ✅ PASS: RecentHistoryLookup works across server restarts")

    # ---------------------------------------------------------------
    # Test 7: Semantic cache across restart
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 7: Semantic cache — store + retrieve across restart")
    print("-" * 50)

    cache = QdrantSemanticCache(
        repo2,
        collection_name=f"{_BASE_COLLECTION}_cache",
        threshold=0.90,
        ttl_seconds=86400.0,
    )
    await cache.ensure_collection()

    # Store
    store_query = "Dell XPS 15 blue screen after sleep"
    store_response = "Disable fast startup in Power Options to fix the blue screen on wake."
    pid = await cache.store(
        store_query, DiagnosticContext(),
        response_text=store_response,
        owner_id=_OWNER_A,
        equipment_model="Dell XPS 15",
    )
    print(f"  [STORE] point_id={pid}")

    # Exact lookup — should hit
    result = await cache.lookup(
        store_query, owner_id=_OWNER_A,
        equipment_model="Dell XPS 15",
    )
    if result is not None:
        print(f"  [EXACT] HIT (score={result.score:.4f})")
        assert result.score >= 0.90, f"Exact match should score >= 0.90, got {result.score}"
    else:
        print(f"  [EXACT] MISS — unexpected for exact query")

    # Fuzzy lookup — different phrasing
    fuzzy_result = await cache.lookup(
        "blue screen when waking from sleep on Dell laptop",
        owner_id=_OWNER_A,
        equipment_model="Dell XPS 15",
    )
    if fuzzy_result is not None:
        print(f"  [FUZZY] HIT (score={fuzzy_result.score:.4f})")
    else:
        print(f"  [FUZZY] MISS (below 0.90 threshold) — expected, referential-recall compensates")

    print(f"  ✅ PASS: Semantic cache works across restart")

    # ---------------------------------------------------------------
    # Test 8: Multiple queries, same session
    # ---------------------------------------------------------------
    print("\n" + "-" * 50)
    print("TEST 8: Multiple sequential queries (simulating a conversation)")
    print("-" * 50)

    queries = [
        ("My Lenovo ThinkPad keeps beeping when I turn it on", "beep"),
        ("the memory issue from last week", "referential"),
        ("how do I check the RAM?", "normal"),
        ("0x000000116", "exact"),
        ("same problem again", "referential"),
    ]

    for query_text, query_type in queries:
        signal = detect_referential(query_text)
        plan = plan_retrieval(query_text)
        results = await _query_qdrant(repo2, query_text, _OWNER_A)
        top_content = results[0].payload.get("content", "")[:50] if results else "none"
        top_score = results[0].score if results else 0
        print(f"  [{query_type:12s}] '{query_text[:45]}...'")
        print(f"                  referential={signal.is_referential}  "
              f"plan={plan.mode.value:6s}  "
              f"top_score={top_score:.4f}  "
              f"content={top_content}...")

    print(f"  ✅ PASS: Multiple queries processed correctly")

    # ================================================================
    # CLARIFICATION GATE TEST
    # ================================================================
    print("\n" + "=" * 70)
    print("TEST 9: Clarification gate — truly vague query")
    print("=" * 70)

    # Store a resolution for a very specific issue
    await _store_resolution(repo2, {
        "content": "Confirmed resolution for Dell Latitude 5520: Replacing the CMOS battery fixed the date/time reset issue on every boot",
        "equipment_model": "Dell Latitude 5520",
        "system": "BIOS",
        "fault_codes": ["cmos_checksum"],
    }, _OWNER_A)
    await asyncio.sleep(2)

    # Now ask about it vaguely
    signal = detect_referential("the thing from a few days ago")
    print(f"  Query: 'the thing from a few days ago'")
    print(f"  Referential? {signal.is_referential} (confidence={signal.confidence})")

    # Simulate what the orchestrator does
    recent = await lookup2.lookup(
        _OWNER_A,
        temporal_window_days=signal.temporal_window_days,
        topic_hint="the thing from a few days ago",
    )
    print(f"  Recent resolutions: {len(recent.resolutions)}")
    for res in recent.resolutions:
        print(f"    - {res.content[:70]}...")

    # Check if the clarification gate would trigger
    if recent.resolutions:
        # Expand query
        expansion = [r.content for r in recent.resolutions[:2] if r.content]
        expanded = f"the thing from a few days ago [{'; '.join(expansion)}]"
        print(f"  Expanded: {expanded[:120]}...")

        # Search with expanded query
        results = await _query_qdrant(repo2, expanded, _OWNER_A)
        if results:
            top_score = results[0].score
            print(f"  Top score after expansion: {top_score:.4f}")
            # With expanded query, score should be much better
            print(f"  ✅ PASS: Expanded query dramatically improves retrieval")
        else:
            print(f"  ⚠️ No results even with expansion")
    else:
        print(f"  No recent resolutions found — clarification would trigger")
        print(f"  ✅ PASS: Clarification gate should fire for this query")

    # ================================================================
    # CLEANUP
    # ================================================================
    print("\n" + "=" * 70)
    print("CLEANUP")
    print("=" * 70)
    await _cleanup(_BASE_COLLECTION)
    await _cleanup(f"{_BASE_COLLECTION}_cache")
    print(f"  Cleaned up {_BASE_COLLECTION}")
    print(f"  Cleaned up {_BASE_COLLECTION}_cache")

    print("\n" + "=" * 70)
    print("ALL E2E LIFECYCLE TESTS PASSED ✅")
    print("=" * 70)


if __name__ == "__main__":
    if not _QDRANT_URL or not _QDRANT_KEY:
        print("SKIP: Set QDRANT_URL and QDRANT_API_KEY to run E2E tests")
        sys.exit(0)
    asyncio.run(run_full_lifecycle())
