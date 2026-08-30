"""
End-to-end semantic cache test with REAL Qdrant.

Proves the full cycle:
  1. Start fresh cache -> store a response to a query
  2. Create a NEW cache instance (simulates server restart)
  3. Look up with a fuzzy/approximate version of the original query
  4. Verify the cache hits based on real vector similarity

Two modes:
  - QDRANT_URL + QDRANT_API_KEY set -> uses Qdrant Cloud (cloud_inference=True)
  - Neither set -> spins up Docker Qdrant locally (fastembed)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qdrant_client import AsyncQdrantClient

from fieldmate.brain.qdrant.config import QdrantConfig
from fieldmate.brain.qdrant.repository import QdrantMemoryRepository
from fieldmate.brain.retrieval.context import DiagnosticContext
from fieldmate.brain.retrieval.semantic_cache import QdrantSemanticCache

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_QDRANT_URL = os.getenv("QDRANT_URL", "")
_QDRANT_KEY = os.getenv("QDRANT_API_KEY", "")
_USE_CLOUD = bool(_QDRANT_URL and _QDRANT_KEY)
_USE_DOCKER = not _USE_CLOUD and shutil.which("docker") is not None

if not _USE_CLOUD and not _USE_DOCKER:
    pytestmark = pytest.mark.skipif(
        True,
        reason="Set QDRANT_URL/QDRANT_API_KEY for cloud, or install Docker for local",
    )
else:
    pytestmark = []

QDRANT_CONTAINER = "fieldmate-test-qdrant"
QDRANT_PORT = 6333
LOCAL_URL = f"http://localhost:{QDRANT_PORT}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _qdrant_backend():
    """Start Qdrant backend (Docker or cloud), clean up after."""
    if _USE_CLOUD:
        # Cloud mode — no container to manage, just yield
        yield
        return

    # Docker mode
    subprocess.run(
        ["docker", "rm", "-f", QDRANT_CONTAINER],
        capture_output=True,
        timeout=10,
    )
    subprocess.run(
        [
            "docker", "run", "-d",
            "--name", QDRANT_CONTAINER,
            "-p", f"{QDRANT_PORT}:6333",
            "-p", "6334:6334",
            "qdrant/qdrant:latest",
        ],
        capture_output=True,
        timeout=30,
    )
    for _ in range(30):
        try:
            import httpx
            r = httpx.get(f"{LOCAL_URL}/healthz", timeout=2)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        pytest.fail("Qdrant container did not become healthy within 30s")

    yield

    subprocess.run(
        ["docker", "rm", "-f", QDRANT_CONTAINER],
        capture_output=True,
        timeout=10,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_url() -> str:
    return _QDRANT_URL if _USE_CLOUD else LOCAL_URL


def _get_api_key() -> str:
    return _QDRANT_KEY if _USE_CLOUD else ""


def _local_config(collection: str) -> QdrantConfig:
    return QdrantConfig(
        url=_get_url(),
        api_key=_get_api_key(),
        collection_name=collection,
        dense_model="sentence-transformers/all-minilm-l6-v2",
        dense_vector_size=384,
        sparse_model="qdrant/bm25",
        dense_vector_name="dense",
        sparse_vector_name="bm25",
        timeout_seconds=30.0,
    )


def _local_repo(collection: str) -> QdrantMemoryRepository:
    """Create a repository with appropriate inference mode."""
    config = _local_config(collection)
    repo = QdrantMemoryRepository(config)
    if _USE_CLOUD:
        # Qdrant Cloud handles embedding server-side
        repo.client = AsyncQdrantClient(
            url=config.url,
            api_key=config.api_key,
            cloud_inference=True,
            timeout=config.timeout_seconds,
        )
    else:
        # Local Qdrant uses fastembed
        repo.client = AsyncQdrantClient(
            url=config.url,
            timeout=config.timeout_seconds,
        )
    return repo


async def _make_cache(
    collection: str = "e2e_cache_test",
    threshold: float = 0.70,
    ttl: float = 86400.0,
) -> tuple[QdrantSemanticCache, QdrantMemoryRepository]:
    repo = _local_repo(collection)
    cache = QdrantSemanticCache(
        repo,
        collection_name=collection,
        threshold=threshold,
        ttl_seconds=ttl,
    )
    return cache, repo


async def _cleanup_collection(collection: str) -> None:
    try:
        client = AsyncQdrantClient(url=_get_url(), api_key=_get_api_key(), timeout=10)
        await client.delete_collection(collection)
        await client.close()
    except Exception:
        pass


# -----------------------------------------------------------------------
# Test 1: Store -> Restart -> Fuzzy Lookup
# -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_store_restart_fuzzy_lookup(_qdrant_backend):
    """
    Full lifecycle:
      1. Store a diagnostic response for a specific query
      2. Drop the cache (simulates server shutdown)
      3. Create a brand-new cache instance (simulates restart)
      4. Look up with fuzzy versions of the original query
      5. Verify cache hits from real vector similarity
    """

    COLLECTION = f"e2e_fuzzy_{uuid.uuid4().hex[:8]}"
    OWNER = "tech_e2e_john"
    ORIGINAL_QUERY = "my laptop keeps beeping when I turn it on"
    CACHED_RESPONSE = (
        "The beeping is a POST beep code indicating a memory (RAM) error. "
        "Power off, reseat the RAM module in slot A1, and retry."
    )

    try:
        # Step 1: Store
        cache_store, repo_store = await _make_cache(COLLECTION)
        point_id = await cache_store.store(
            ORIGINAL_QUERY,
            DiagnosticContext(),
            response_text=CACHED_RESPONSE,
            owner_id=OWNER,
            equipment_model="Dell XPS 15",
            fault_code="0x0000007B",
        )
        assert point_id is not None, "Store should succeed"
        print(f"\n  [STEP 1] Stored response for query: {repr(ORIGINAL_QUERY)}")
        print(f"           Point ID: {point_id}")

        # Step 2: Simulate restart
        await repo_store.client.close()
        del cache_store, repo_store

        cache_lookup, repo_lookup = await _make_cache(COLLECTION)
        print("  [STEP 2] Created fresh cache instance (simulated restart)")

        # Step 3: Fuzzy lookups
        fuzzy_queries = [
            "computer makes beeping noise on startup",
            "beep sound when powering on laptop",
            "POST beep code during boot",
            "my pc beeps on power up",
            "memory error beep on turning laptop on",
            "hear beeping when I switch on the computer",
        ]

        hits = 0
        for fuzzy_query in fuzzy_queries:
            result = await cache_lookup.lookup(
                fuzzy_query,
                owner_id=OWNER,
                equipment_model="Dell XPS 15",
            )
            if result is not None:
                hits += 1
                ctx, score = result
                print(f"  [STEP 3] HIT  score={score:.4f}  query={repr(fuzzy_query)}")
                assert score >= 0.70, f"Score {score} below threshold"
            else:
                print(f"  [STEP 3] MISS               query={repr(fuzzy_query)}")

        print(f"\n  [RESULT] {hits}/{len(fuzzy_queries)} fuzzy queries HIT the cache")

        # Step 4: Unrelated queries should MISS
        unrelated_queries = [
            "wifi adapter not detected by windows",
            "blue screen kernel panic error",
            "fan running at full speed constantly",
            "battery drains from 100 to 0 in 20 minutes",
        ]

        misses = 0
        for unrelated_query in unrelated_queries:
            result = await cache_lookup.lookup(
                unrelated_query,
                owner_id=OWNER,
                equipment_model="Dell XPS 15",
            )
            if result is None:
                misses += 1
                print(f"  [STEP 4] MISS (correct)  query={repr(unrelated_query)}")
            else:
                ctx, score = result
                print(f"  [STEP 4] HIT  score={score:.4f}  query={repr(unrelated_query)}")

        print(f"  [RESULT] {misses}/{len(unrelated_queries)} unrelated queries correctly MISS")

        assert hits > 0, (
            f"Expected at least 1 fuzzy cache hit, got {hits}"
        )
        assert misses == len(unrelated_queries), (
            f"Expected all {len(unrelated_queries)} to miss, "
            f"got {len(unrelated_queries) - misses} false hits"
        )
        print(f"\n  E2E PASSED: {hits} fuzzy hits, {misses} unrelated misses")

    finally:
        await _cleanup_collection(COLLECTION)


# -----------------------------------------------------------------------
# Test 2: Per-User Isolation Across Restart
# -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_per_user_isolation_across_restart(_qdrant_backend):
    """
    Proves per-user isolation survives a restart:
      1. User A stores a response
      2. Restart (fresh cache instance)
      3. User A looks up -> HIT
      4. User B looks up -> MISS (even with same fuzzy query)
    """

    COLLECTION = f"e2e_isolation_{uuid.uuid4().hex[:8]}"
    SHARED_QUERY = "pressure loss in the hydraulic system"
    SHARED_RESPONSE = "Check the hydraulic pump seals for wear. Replace if cracked."

    try:
        cache_a, repo_a = await _make_cache(COLLECTION)
        point_id = await cache_a.store(
            SHARED_QUERY,
            DiagnosticContext(),
            response_text=SHARED_RESPONSE,
            owner_id="user_A",
        )
        assert point_id is not None
        await repo_a.client.close()
        print(f"\n  [STEP 1] User A stored response for: {repr(SHARED_QUERY)}")

        cache_new, repo_new = await _make_cache(COLLECTION)
        print("  [STEP 2] Restarted (fresh cache instance)")

        res_a = await cache_new.lookup(
            "hydraulic system losing pressure steadily",
            owner_id="user_A",
        )
        assert res_a is not None, "User A should get a cache hit"
        ctx_a, score_a = res_a
        print(f"  [STEP 3] User A: HIT score={score_a:.4f}")

        res_b = await cache_new.lookup(
            "hydraulic system losing pressure steadily",
            owner_id="user_B",
        )
        assert res_b is None, "User B should NOT see User A's cache"
        print("  [STEP 4] User B: MISS (isolation enforced)")

        await repo_new.client.close()
        print("\n  PER-USER ISOLATION PASSED across restart")

    finally:
        await _cleanup_collection(COLLECTION)


# -----------------------------------------------------------------------
# Test 3: Exact Query Baseline
# -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_exact_query_cache_hit(_qdrant_backend):
    """
    Baseline: store a query, restart, look up the EXACT same query.
    This should always hit with a high score (>0.95).
    """

    COLLECTION = f"e2e_exact_{uuid.uuid4().hex[:8]}"
    OWNER = "tech_exact"
    QUERY = "Dell XPS 15 blue screen 0x124 WHEA_UNCORRECTABLE_ERROR"
    RESPONSE = "The 0x124 WHEA error indicates a hardware failure. Check CPU temperature and reseat the heatsink."

    try:
        cache_store, repo_store = await _make_cache(COLLECTION)
        point_id = await cache_store.store(
            QUERY,
            DiagnosticContext(),
            response_text=RESPONSE,
            owner_id=OWNER,
            equipment_model="Dell XPS 15",
        )
        assert point_id is not None
        await repo_store.client.close()
        print(f"\n  [STORE] {repr(QUERY)}")

        cache_lookup, repo_lookup = await _make_cache(COLLECTION)

        result = await cache_lookup.lookup(QUERY, owner_id=OWNER)
        assert result is not None, "Exact query should always HIT"
        ctx, score = result
        print(f"  [LOOKUP] Exact query: score={score:.4f}")
        assert score >= 0.95, f"Exact query score {score} should be >= 0.95"

        await repo_lookup.client.close()
        print("\n  EXACT QUERY BASELINE PASSED")

    finally:
        await _cleanup_collection(COLLECTION)
