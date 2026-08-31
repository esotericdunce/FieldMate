"""Recent user-history retrieval for referential queries.

When a user says "the driver issue I had a few days back", pure
semantic search may fail because the query is too vague. This module
searches the user's recent memories within a time window to provide
context for query expansion.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from qdrant_client import models

from uuid import uuid4

from fieldmate.brain.qdrant.repository import QdrantMemoryRepository
from fieldmate.brain.retrieval.evidence import Evidence, normalize_evidence

logger = logging.getLogger(__name__)


# ============================================================
# RESULT
# ============================================================


@dataclass(frozen=True)
class RecentHistoryResult:
    """Recent memories for a specific user within a time window."""

    resolutions: tuple[Evidence, ...]
    recent_queries: tuple[str, ...]
    recent_utterances: tuple[str, ...]
    equipment_context: dict[str, str | None]
    query_expansion: str


# ============================================================
# LOOKUP
# ============================================================


class RecentHistoryLookup:
    """
    Searches a user's recent memories in Qdrant.

    Used when a referential query is detected to provide
    temporal context that pure semantic search misses.
    """

    def __init__(
        self,
        repository: QdrantMemoryRepository,
        *,
        default_window_days: int = 7,
        max_results: int = 5,
        conversation_history_ttl_days: int = 30,
        max_utterances_per_owner: int = 200,
    ) -> None:
        self.repository = repository
        self.default_window_days = default_window_days
        self.max_results = max_results
        self.conversation_history_ttl_days = conversation_history_ttl_days
        self.max_utterances_per_owner = max_utterances_per_owner

    async def lookup(
        self,
        owner_id: str | None,
        *,
        temporal_window_days: int | None = None,
        topic_hint: str | None = None,
    ) -> RecentHistoryResult:
        """
        Find this user's recent memories.

        Searches:
        1. RESOLUTION memories from the last N days
        2. Semantic cache entries (recent queries)

        Returns recent resolutions and an enriched query
        for the main retrieval pipeline.
        """
        if not owner_id:
            return RecentHistoryResult(
                resolutions=(),
                recent_queries=(),
                recent_utterances=(),
                equipment_context={},
                query_expansion="",
            )

        window = temporal_window_days or self.default_window_days
        min_created = int(time.time()) - (window * 86400)

        # Search for recent resolutions by this user
        resolutions = await self._search_recent_resolutions(
            owner_id, min_created
        )

        # Search semantic cache for recent queries by this user
        recent_queries = await self._search_recent_cache(
            owner_id, min_created
        )

        # Extract equipment context from most recent memory
        equipment = self._extract_equipment(resolutions)

        # Search for recent utterances
        recent_utterances = await self._search_recent_utterances(
            owner_id, min_created
        )

        # Build query expansion from recent context
        expansion = self._build_expansion(
            resolutions, recent_queries, recent_utterances
        )

        logger.info(
            ">>> RECENT HISTORY: owner=%s window=%dd "
            "resolutions=%d queries=%d expansion=%r",
            owner_id,
            window,
            len(resolutions),
            len(recent_queries),
            expansion[:80] if expansion else "",
        )

        return RecentHistoryResult(
            resolutions=resolutions,
            recent_queries=recent_queries,
            recent_utterances=recent_utterances,
            equipment_context=equipment,
            query_expansion=expansion,
        )

    async def _search_recent_resolutions(
        self, owner_id: str, min_created: int
    ) -> tuple[Evidence, ...]:
        """Search Qdrant for this user's recent RESOLUTION memories."""
        try:
            # NOTE: created_at is stored as ISO string in the
            # repository but Range filter expects numeric.
            # We filter by owner_id + memory_type in Qdrant
            # and post-filter by time in Python.
            filter_cond = models.Filter(
                must=[
                    models.FieldCondition(
                        key="owner_id",
                        match=models.MatchValue(value=owner_id),
                    ),
                    models.FieldCondition(
                        key="memory_type",
                        match=models.MatchValue(value="resolution"),
                    ),
                ]
            )

            result = await self.repository.client.query_points(
                collection_name=self.repository.config.collection_name,
                query=models.Document(
                    text="recent resolutions",
                    model=self.repository.config.dense_model,
                ),
                using=self.repository.config.dense_vector_name,
                query_filter=filter_cond,
                limit=self.max_results,
                with_payload=models.PayloadSelectorInclude(
                    include=[
                        "memory_id",
                        "memory_type",
                        "content",
                        "confidence",
                        "equipment_model",
                        "fault_codes",
                        "created_at",
                        "status",
                    ]
                ),
            )

            # Post-filter by created_at (ISO string in Qdrant)
            filtered = []
            for point in (result.points or []):
                if not point.payload or not point.payload.get("content"):
                    continue
                created = self._parse_created_at(
                    point.payload.get("created_at", 0)
                )
                if created >= min_created:
                    filtered.append(point)

            return tuple(
                ev
                for point in filtered
                for ev in normalize_evidence(
                    [point],
                    retrieval_mode="recent_history",
                )
            )
        except Exception as exc:
            logger.debug(
                "Recent resolution search failed: %s", exc
            )
            return ()

    async def _search_recent_cache(
        self, owner_id: str, min_created: int
    ) -> tuple[str, ...]:
        """Search semantic cache for recent queries by this user."""
        try:
            # created_at is ISO string, filter in Python instead
            filter_cond = models.Filter(
                must=[
                    models.FieldCondition(
                        key="owner_id",
                        match=models.MatchValue(value=owner_id),
                    ),
                ]
            )

            result = await self.repository.client.query_points(
                collection_name="fieldmate_semantic_cache",
                query=models.Document(
                    text="recent queries",
                    model=self.repository.config.dense_model,
                ),
                using=self.repository.config.dense_vector_name,
                query_filter=filter_cond,
                limit=self.max_results,
                with_payload=models.PayloadSelectorInclude(
                    include=["query", "response_text", "created_at"]
                ),
            )

            queries: list[str] = []
            for point in (result.points or []):
                if not point.payload:
                    continue
                created = self._parse_created_at(
                    point.payload.get("created_at", 0)
                )
                if created >= min_created:
                    q = point.payload.get("query", "")
                    if q:
                        queries.append(q)
            return tuple(queries)
        except Exception as exc:
            logger.debug(
                "Recent cache search failed: %s", exc
            )
            return ()

    def _extract_equipment(
        self, resolutions: tuple[Evidence, ...]
    ) -> dict[str, str | None]:
        """Extract equipment context from the most recent resolution."""
        if not resolutions:
            return {}
        most_recent = resolutions[0]
        return {
            "equipment_model": most_recent.equipment_model,
        }

    @staticmethod
    def _parse_created_at(value: Any) -> float:
        """Parse created_at from ISO string or epoch to epoch seconds."""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                from datetime import datetime, timezone
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return dt.timestamp()
            except (ValueError, TypeError):
                pass
        return 0.0

    async def store_utterance(
        self,
        owner_id: str,
        text: str,
        role: str = "user",
    ) -> None:
        """Store a conversation utterance for future retrieval."""
        if not owner_id or not text or not text.strip():
            return
        try:
            from qdrant_client import models as qm
            import time as _time
            point_id = str(uuid4())
            payload = {
                "owner_id": owner_id,
                "text": text.strip(),
                "role": role,
                "created_at": int(_time.time()),
            }
            await self.repository.client.upsert(
                collection_name="fieldmate_conversation_history",
                points=[
                    qm.PointStruct(id=point_id, payload=payload, vector={})
                ],
            )
        except Exception:
            logger.debug("Failed to store utterance", exc_info=True)

    async def _search_recent_utterances(
        self, owner_id: str, min_created: int
    ) -> tuple[str, ...]:
        """Search for recent user utterances by this owner."""
        try:
            from qdrant_client import models as qm
            filter_cond = qm.Filter(
                must=[
                    qm.FieldCondition(
                        key="owner_id",
                        match=qm.MatchValue(value=owner_id),
                    ),
                ]
            )
            result = await self.repository.client.query_points(
                collection_name="fieldmate_conversation_history",
                query=qm.Document(
                    text="recent conversation",
                    model=self.repository.config.dense_model,
                ),
                using=self.repository.config.dense_vector_name,
                query_filter=filter_cond,
                limit=self.max_results,
                with_payload=qm.PayloadSelectorInclude(
                    include=["text", "role", "created_at"]
                ),
            )
            utterances: list[str] = []
            for point in (result.points or []):
                if not point.payload:
                    continue
                created = RecentHistoryLookup._parse_created_at(
                    point.payload.get("created_at", 0)
                )
                if created >= min_created:
                    role = point.payload.get("role", "user")
                    text = point.payload.get("text", "")
                    if text and role == "user":
                        utterances.append(text)
            return tuple(utterances)
        except Exception as exc:
            logger.debug("Recent utterance search failed: %s", exc)
            return ()

    async def ensure_conversation_history_collection(self) -> None:
        """Create the conversation history collection if it doesn't exist."""
        try:
            from qdrant_client import models as qm
            collections = await self.repository.client.get_collections()
            names = [c.name for c in (collections.collections or [])]
            col_name = "fieldmate_conversation_history"
            if col_name not in names:
                await self.repository.client.create_collection(
                    collection_name=col_name,
                    vectors_config={
                        self.repository.config.dense_vector_name: qm.VectorParams(
                            size=self.repository.config.dense_vector_size,
                            distance=qm.Distance.COSINE,
                        )
                    },
                )

            # Ensure payload indexes exist (safe to call even if they already exist)
            for field_name, schema in [
                ("owner_id", qm.PayloadSchemaType.KEYWORD),
                ("created_at", qm.PayloadSchemaType.INTEGER),
            ]:
                try:
                    await self.repository.client.create_payload_index(
                        collection_name=col_name,
                        field_name=field_name,
                        field_schema=schema,
                        wait=True,
                    )
                except Exception:
                    pass  # Index already exists or not supported -- non-fatal
        except Exception:
            logger.debug("Failed to create conversation_history collection", exc_info=True)

    async def cleanup_conversation_history(self) -> None:
        """Prune old utterances beyond TTL and enforce per-owner size limit.

        This is cheap enough to call on every turn — Qdrant delete-by-filter
        is a single write operation.
        """
        try:
            from qdrant_client import models as qm
            import time as _time

            # 1. Delete entries older than TTL
            min_created = int(_time.time()) - (
                self.conversation_history_ttl_days * 86400
            )
            # created_at is stored as int epoch, so we can use Range filter
            # but Qdrant Range works on integer payloads. Since we store
            # created_at as int, this works directly.
            await self.repository.client.delete(
                collection_name="fieldmate_conversation_history",
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(
                                key="created_at",
                                range=qm.Range(lt=float(min_created)),
                            ),
                        ]
                    )
                ),
            )

            # 2. Per-owner size limit: keep only the N most recent per owner
            # Query all owners, then for each, delete oldest beyond limit.
            # This is a best-effort cleanup — exact per-owner counting
            # requires multiple queries, but the TTL handles the heavy lifting.
            # For the size limit, we rely on the TTL being the primary
            # growth control. The per-owner limit is a safety net.
            if self.max_utterances_per_owner < 500:
                # Only enforce if the limit is reasonable
                owners_result = await self.repository.client.scroll(
                    collection_name="fieldmate_conversation_history",
                    limit=1000,
                    with_payload=qm.PayloadSelectorInclude(
                        include=["owner_id", "created_at"]
                    ),
                    with_vectors=False,
                )
                # Group by owner
                owner_counts: dict[str, list[tuple[str, int]]] = {}
                for point in (owners_result[0] or []):
                    if not point.payload:
                        continue
                    oid = point.payload.get("owner_id", "")
                    created = point.payload.get("created_at", 0)
                    if oid:
                        owner_counts.setdefault(oid, []).append(
                            (str(point.id), int(created) if isinstance(created, (int, float)) else 0)
                        )

                # For owners over the limit, delete oldest entries
                for oid, entries in owner_counts.items():
                    if len(entries) <= self.max_utterances_per_owner:
                        continue
                    entries.sort(key=lambda x: x[1], reverse=True)
                    to_delete = [
                        eid for eid, _ in entries[self.max_utterances_per_owner:]
                    ]
                    if to_delete:
                        await self.repository.client.delete(
                            collection_name="fieldmate_conversation_history",
                            points_selector=qm.PointIdsList(points=to_delete),
                        )
                        logger.debug(
                            ">>> CONVERSATION HISTORY CLEANUP: owner=%s deleted=%d",
                            oid, len(to_delete),
                        )

        except Exception:
            logger.debug("Conversation history cleanup failed", exc_info=True)

    def _build_expansion(
        self,
        resolutions: tuple[Evidence, ...],
        recent_queries: tuple[str, ...],
        recent_utterances: tuple[str, ...] = (),
    ) -> str:
        """
        Build a query expansion string from recent context.

        This enriches vague referential queries with specifics
        from the user's recent history.
        """
        parts: list[str] = []

        # Add recent resolution topics (highest value)
        for res in resolutions[:3]:
            content = res.content
            if content:
                # Extract the key part after "Confirmed resolution for X:"
                if ":" in content:
                    parts.append(content.split(":", 1)[1].strip())
                else:
                    parts.append(content)

        # Add recent query topics (lower value, but provides signal)
        for q in recent_queries[:2]:
            parts.append(q)

        # Add recent user utterances (lowest value, but provides
        # conversation context that pure resolution search misses)
        for u in recent_utterances[:3]:
            parts.append(f"user said: {u}")

        return " | ".join(parts) if parts else ""
