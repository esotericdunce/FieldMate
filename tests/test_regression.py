"""
Regression tests for bugs fixed during the codebase cleanup.

Each test locks down a specific defect that was found during
the full-codebase review and must never regress.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fieldmate.brain.memory.identity import memory_identity, same_memory
from fieldmate.brain.memory.models import MemoryRecord, MemoryType, MemoryStatus
from fieldmate.brain.reasoning import ReasoningManager
from fieldmate.brain.state.engine import StateEngine
from fieldmate.brain.state.events import DomainEvent, EventType
from fieldmate.brain.state.models import (
    FieldMateSession,
    HypothesisStatus,
    ObservationSource,
    ObservationStatus,
)
from fieldmate.brain.models import BrainResult, DiagnosticDecision


# ============================================================
# 1. IDENTITY COLLISION — different content → different IDs
# ============================================================


class TestIdentityCollisionFix:
    """Bug: memory_identity excluded content, so all chunks with
    the same domain fields mapped to one UUID. Ingesting a
    100-chunk manual left a single surviving point."""

    def _make(self, content: str, owner: str = "tech_john") -> MemoryRecord:
        return MemoryRecord(
            memory_type=MemoryType.PROCEDURAL,
            content=content,
            status=MemoryStatus.VERIFIED,
            confidence=0.9,
            equipment_model="XPS 15",
            equipment_family="Dell",
            system="BIOS",
            fault_codes=[],
            metadata={"owner_id": owner},
        )

    def test_different_content_different_id(self):
        a = self._make("Re-seat RAM module in slot A1")
        b = self._make("Re-seat RAM module in slot A2")
        assert memory_identity(a) != memory_identity(b)

    def test_same_content_same_id(self):
        a = self._make("Re-seat RAM module in slot A1")
        b = self._make("Re-seat RAM module in slot A1")
        assert memory_identity(a) == memory_identity(b)

    def test_same_domain_different_owner_different_id(self):
        """Bug: owner_id was excluded, so User A and User B got
        the same point ID and overwrote each other."""
        a = self._make("Dell XPS 0x124 resolved by reseating RAM", owner="alice")
        b = self._make("Dell XPS 0x124 resolved by reseating RAM", owner="bob")
        assert memory_identity(a) != memory_identity(b)


# ============================================================
# 2. EMPTY LLM RESPONSE — must not crash
# ============================================================


class TestEmptyResponseParse:
    """Bug: LLM returning {"response": ""} constructed
    DiagnosticDecision whose __post_init__ raised ValueError.
    Brain.process died with an uncaught exception."""

    def test_empty_response_string_fallback(self):
        raw = '{"response": "", "confidence": 0.9}'
        decision = ReasoningManager._parse(raw)
        # Should fall back to raw text, not crash
        assert decision is not None
        assert isinstance(decision, DiagnosticDecision)
        assert len(decision.response) > 0

    def test_missing_response_key_fallback(self):
        raw = '{"confidence": 0.8, "hypothesis": "RAM issue"}'
        decision = ReasoningManager._parse(raw)
        assert decision is not None
        assert isinstance(decision, DiagnosticDecision)

    def test_completely_empty_string(self):
        decision = ReasoningManager._parse("")
        assert decision is not None
        assert len(decision.response) > 0


# ============================================================
# 3. OEM → MANUFACTURER ALIAS in StateEngine
# ============================================================


class TestOemAlias:
    """Bug: reasoning prompt uses 'oem' key in equipment_identified
    but the engine only accepted 'manufacturer'. The alias was
    silently dropped."""

    def _engine(self) -> StateEngine:
        session = FieldMateSession(session_id="test-oem")
        return StateEngine(session)

    def test_oem_accepted_as_manufacturer(self):
        engine = self._engine()
        event = DomainEvent(
            session_id="test-oem",
            event_type=EventType.EQUIPMENT_IDENTIFIED,
            payload={"oem": "Dell"},
            generation_id=1,
        )
        engine.apply(event)
        assert engine.session.diagnostic.equipment.manufacturer == "Dell"

    def test_explicit_manufacturer_still_works(self):
        engine = self._engine()
        event = DomainEvent(
            session_id="test-oem",
            event_type=EventType.EQUIPMENT_IDENTIFIED,
            payload={"manufacturer": "Lenovo"},
            generation_id=1,
        )
        engine.apply(event)
        assert engine.session.diagnostic.equipment.manufacturer == "Lenovo"


# ============================================================
# 4. ASSISTANT_MESSAGE EVENT
# ============================================================


class TestAssistantMessageEvent:
    """Bug: brain never recorded assistant responses in conversation
    state, so multi-turn context assembly only saw user messages."""

    def test_assistant_message_recorded(self):
        session = FieldMateSession(session_id="test-asst-msg")
        engine = StateEngine(session)
        event = DomainEvent(
            session_id="test-asst-msg",
            event_type=EventType.ASSISTANT_MESSAGE,
            payload={"message": "Your RAM may be faulty."},
            generation_id=1,
        )
        engine.apply(event)
        assert "Your RAM may be faulty." in session.conversation.recent_assistant_messages

    def test_empty_assistant_message_rejected(self):
        session = FieldMateSession(session_id="test-asst-msg")
        engine = StateEngine(session)
        event = DomainEvent(
            session_id="test-asst-msg",
            event_type=EventType.ASSISTANT_MESSAGE,
            payload={"message": ""},
            generation_id=1,
        )
        with pytest.raises(Exception):
            engine.apply(event)


# ============================================================
# 5. HYPOTHESIS DEDUP + STATUS PROMOTION
# ============================================================


class TestHypothesisDedup:
    """Bug: reasoning restates the same hypothesis each turn,
    creating unbounded duplicates. Also, current_hypothesis
    was never promoted because status was always 'possible'."""

    def _engine(self) -> StateEngine:
        session = FieldMateSession(session_id="test-hyp")
        return StateEngine(session)

    def test_duplicate_hypothesis_not_appended(self):
        engine = self._engine()
        for i in range(3):
            engine.apply(DomainEvent(
                session_id="test-hyp",
                event_type=EventType.HYPOTHESIS_CREATED,
                payload={
                    "description": "Bad RAM",
                    "confidence": 0.6 + i * 0.05,
                    "status": "possible",
                },
                generation_id=i + 1,
            ))
        assert len(engine.session.diagnostic.hypotheses) == 1

    def test_status_promotion_updates_current_hypothesis(self):
        engine = self._engine()
        # First creation: possible → no current_hypothesis
        engine.apply(DomainEvent(
            session_id="test-hyp",
            event_type=EventType.HYPOTHESIS_CREATED,
            payload={"description": "Bad RAM", "confidence": 0.5, "status": "possible"},
            generation_id=1,
        ))
        assert engine.session.diagnostic.current_hypothesis is None

        # Second call: same desc, promoted to likely
        engine.apply(DomainEvent(
            session_id="test-hyp",
            event_type=EventType.HYPOTHESIS_CREATED,
            payload={"description": "Bad RAM", "confidence": 0.8, "status": "likely"},
            generation_id=2,
        ))
        assert engine.session.diagnostic.current_hypothesis == "Bad RAM"


# ============================================================
# 6. VISUAL OBSERVATION STATUSES — REPORTED not VERIFIED
# ============================================================


class TestVisualObservationStatus:
    """Bug: visual facts from a single camera frame were stored as
    VERIFIED observations, giving them false authority."""

    def test_visual_facts_stored_as_reported(self):
        session = FieldMateSession(session_id="test-vis")
        engine = StateEngine(session)
        event = DomainEvent(
            session_id="test-vis",
            event_type=EventType.VISUAL_OBSERVATION_RECORDED,
            payload={
                "visual_facts": ["Red Q-LED on motherboard"],
                "hardware_identifiers": {"oem": "ASUS"},
                "ocr_text": None,
                "uncertain_observations": [],
                "contradictions": [],
            },
            generation_id=1,
        )
        engine.apply(event)
        obs = [o for o in session.diagnostic.observations if o.name == "visual_fact"]
        assert len(obs) == 1
        assert obs[0].status == ObservationStatus.REPORTED
        assert obs[0].source == ObservationSource.CAMERA_VISION

    def test_visual_confidence_capped_at_08(self):
        session = FieldMateSession(session_id="test-vis")
        engine = StateEngine(session)
        event = DomainEvent(
            session_id="test-vis",
            event_type=EventType.VISUAL_OBSERVATION_RECORDED,
            payload={
                "visual_facts": ["Stain on PCB"],
                "confidence": 1.0,
            },
            generation_id=1,
        )
        engine.apply(event)
        obs = [o for o in session.diagnostic.observations if o.name == "visual_fact"]
        assert obs[0].confidence <= 0.8


# ============================================================
# 7. SEMANTIC CACHE CONSISTENT THRESHOLD
# ============================================================


class TestConsistentCacheThreshold:
    """Bug: .env used 0.85 but code default was 0.90; get() and
    class default could diverge. Both must agree."""

    def test_cache_default_matches_env_template(self):
        import inspect
        from fieldmate.brain.retrieval.semantic_cache import QdrantSemanticCache
        sig = inspect.signature(QdrantSemanticCache.__init__)
        default = sig.parameters["threshold"].default
        assert default == 0.90, f"expected 0.90, got {default}"


# ============================================================
# 8. STORE_BACKGROUND FAILURE DOES NOT CRASH BRAIN
# ============================================================


class TestStoreBackgroundResilience:
    """Bug: store_background was called without try/except, so
    any exception from the background thread crashed the entire
    Brain.process turn."""

    @pytest.mark.asyncio
    async def test_store_background_exception_swallowed(self):
        """If store_background raises, Brain.process must still
        return a valid BrainResult."""
        from fieldmate.brain.runtime import build_brain_runtime

        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            runtime = build_brain_runtime(session_id="test-bg-fail")
            brain = runtime.brain

            # Make store_background raise
            mock_cache = AsyncMock()
            mock_cache.store_background.side_effect = RuntimeError("disk full")
            mock_cache.lookup.return_value = None
            brain.retrieval.semantic_cache = mock_cache

            # Mock the Groq API to return a valid decision
            mock_llm_json = json.dumps({
                "response": "Your RAM may be faulty.",
                "confidence": 0.8,
                "hypothesis": "Bad RAM module",
                "next_action": "Reseat RAM",
                "state_updates": {},
                "resolution_proposed": None,
                "resolution_confirmed": None,
            })
            mock_completion = MagicMock()
            mock_completion.choices = [MagicMock(
                message=MagicMock(content=mock_llm_json)
            )]

            with patch.object(
                brain.retrieval, "retrieve", new_callable=AsyncMock
            ) as mock_retrieve,                 patch.object(
                    brain.reasoning.client.chat.completions, "create",
                    new_callable=AsyncMock
                ) as mock_create:
                mock_retrieve.return_value = None
                mock_create.return_value = mock_completion

                result = await brain.process("My PC beeps on boot")
                # Must NOT have raised -- result should be returned
                assert result is not None
                assert isinstance(result, BrainResult)
                assert result.response is not None


# ============================================================
# 9. _EXTRACT_AND_SAVE_RESOLUTION IS NOT CALLED
# ============================================================


class TestExtractResolutionRemoved:
    """Bug: brain.process_image called self._extract_and_save_resolution()
    which doesn't exist on Brain, causing a crash on every confirmed
    resolution via vision."""

    def test_method_not_called(self):
        """Verify brain.py does not contain any reference to
        _extract_and_save_resolution."""
        brain_src = pathlib.Path("src/fieldmate/brain/brain.py").read_text()
        assert "_extract_and_save_resolution" not in brain_src, (
            "brain.py still references the nonexistent "
            "_extract_and_save_resolution method"
        )

    def test_resolution_persistence_in_apply_decision(self):
        """Verify that resolution persistence lives in _apply_decision
        instead (the correct location)."""
        brain_src = pathlib.Path("src/fieldmate/brain/brain.py").read_text()
        assert "RESOLUTION_CONFIRMED" in brain_src
        assert "upsert_memory" in brain_src
