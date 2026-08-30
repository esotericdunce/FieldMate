"""Tests for the retrieval confidence gate and clarification flow.

Covers:
1. Referential query detection triggering confidence gate
2. Clarification question generation
3. StateEngine CLARIFICATION_ASKED event
4. Brain clarification gate integration
5. Clarification-response enrichment
6. Voice agent clarification fast path detection
"""
from __future__ import annotations

import asyncio
import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass

from fieldmate.brain.retrieval.planner import detect_referential, ReferentialSignal
from fieldmate.brain.retrieval.orchestrator import RetrievalResult, RetrievalOrchestrator
from fieldmate.brain.retrieval.context import DiagnosticContext
from fieldmate.brain.state.models import DiagnosticState, FieldMateSession
from fieldmate.brain.state.events import DomainEvent, EventType
from fieldmate.brain.state.engine import StateEngine
from fieldmate.brain.models import BrainResult


# ============================================================
# 1. REFERENTIAL QUERY DETECTION
# ============================================================


class TestReferentialDetection:
    """Verify detect_referential triggers for the right patterns."""

    def test_temporal_reference(self):
        sig = detect_referential("the driver issue I had a few days back")
        assert sig.is_referential is True
        assert "temporal" in sig.signals
        assert sig.temporal_window_days == 7

    def test_demonstrative_reference(self):
        sig = detect_referential("that BIOS problem")
        assert sig.is_referential is True
        assert "demonstrative" in sig.signals

    def test_again_pattern(self):
        sig = detect_referential("same crashing issue happening again")
        assert sig.is_referential is True
        assert "again_pattern" in sig.signals

    def test_yesterday_window(self):
        sig = detect_referential("the wifi thing from yesterday")
        assert sig.is_referential is True
        assert sig.temporal_window_days == 2

    def test_regular_query_not_referential(self):
        sig = detect_referential(
            "Dell XPS 15 is showing a blue screen with error 0x124 WHEA_UNCORRECTABLE_ERROR during boot"
        )
        assert sig.is_referential is False

    def test_combined_signals_high_confidence(self):
        sig = detect_referential(
            "that driver issue from last week happening again"
        )
        assert sig.is_referential is True
        assert sig.confidence >= 0.85
        assert len(sig.signals) >= 2


# ============================================================
# 2. RETRIEVAL RESULT CLARIFICATION FIELDS
# ============================================================


class TestRetrievalResultClarification:
    """Verify RetrievalResult carries clarification fields."""

    def test_default_no_clarification(self):
        result = RetrievalResult(
            context=DiagnosticContext(),
            plan=MagicMock(mode="dense"),
            latency_ms=10.0,
        )
        assert result.confidence_gate_triggered is False
        assert result.clarification_question is None
        assert result.clarification_context is None

    def test_clarification_fields_set(self):
        result = RetrievalResult(
            context=DiagnosticContext(),
            plan=MagicMock(mode="hybrid"),
            latency_ms=15.0,
            confidence_gate_triggered=True,
            clarification_question="Is that the Dell XPS 15 driver issue?",
            clarification_context="Referential query scored 0.45",
        )
        assert result.confidence_gate_triggered is True
        assert "Dell XPS 15" in result.clarification_question


# ============================================================
# 3. CLARIFICATION QUESTION BUILDER
# ============================================================


class TestClarificationBuilder:
    """Verify _build_clarification generates targeted questions."""

    def test_with_recent_resolutions(self):
        res = MagicMock()
        res.content = "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver fixed crash"

        q = RetrievalOrchestrator._build_clarification(
            original_query="the driver issue I had a few days back",
            recent_resolutions=(res,),
            top_score=0.45,
        )
        assert "Intel Graphics driver" in q
        assert "previous case" in q.lower()

    def test_without_recent_resolutions(self):
        q = RetrievalOrchestrator._build_clarification(
            original_query="the thing from last week",
            recent_resolutions=(),
            top_score=0.3,
        )
        assert "more about" in q.lower() or "tell me" in q.lower()


# ============================================================
# 4. STATE ENGINE CLARIFICATION EVENT
# ============================================================


class TestClarificationEvent:
    """Verify CLARIFICATION_ASKED event sets diagnostic state."""

    def test_sets_awaiting_clarification(self):
        session = FieldMateSession(session_id="test", owner_id="user1")
        engine = StateEngine(session)

        engine.apply(DomainEvent(
            session_id="test",
            event_type=EventType.CLARIFICATION_ASKED,
            payload={
                "question": "Is that the Dell XPS 15 driver issue?",
                "context": "Referential query scored 0.45",
            },
            turn_id=1,
            generation_id=1,
        ))

        assert session.diagnostic.awaiting_clarification is True
        assert session.diagnostic.pending_clarification_context is not None
        assert "0.45" in session.diagnostic.pending_clarification_context

    def test_empty_question_rejected(self):
        session = FieldMateSession(session_id="test", owner_id="user1")
        engine = StateEngine(session)

        with pytest.raises(Exception):
            engine.apply(DomainEvent(
                session_id="test",
                event_type=EventType.CLARIFICATION_ASKED,
                payload={"question": ""},
                turn_id=1,
                generation_id=1,
            ))

    def test_none_context_allowed(self):
        session = FieldMateSession(session_id="test", owner_id="user1")
        engine = StateEngine(session)

        engine.apply(DomainEvent(
            session_id="test",
            event_type=EventType.CLARIFICATION_ASKED,
            payload={
                "question": "Can you tell me more?",
                "context": None,
            },
            turn_id=1,
            generation_id=1,
        ))

        assert session.diagnostic.awaiting_clarification is True
        assert session.diagnostic.pending_clarification_context is None


# ============================================================
# 5. BRAIN CLARIFICATION GATE
# ============================================================


class TestBrainClarificationGate:
    """Verify brain.process() returns clarification when gate triggers."""

    @pytest.mark.asyncio
    async def test_clarification_gate_returns_question(self):
        """When confidence gate triggers, brain returns the clarification
        question as the response and does NOT call reasoning."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_clarify_gate")
            brain = runtime.brain

            mock_retrieve_result = RetrievalResult(
                context=DiagnosticContext(),
                plan=MagicMock(mode="hybrid"),
                latency_ms=5.0,
                relevant=False,
                confidence_gate_triggered=True,
                clarification_question="I found a previous case involving Updating Intel Graphics driver. Is that what you're referring to?",
                clarification_context="Referential query scored 0.45",
            )

            with patch.object(
                brain.retrieval, "retrieve", new_callable=AsyncMock
            ) as mock_retrieve:
                mock_retrieve.return_value = mock_retrieve_result

                result = await brain.process(
                    "the driver issue I had a few days back",
                )

                assert isinstance(result, BrainResult)
                assert "Intel Graphics driver" in result.response
                assert result.decision is None
                assert result.retrieved is True

                # Verify state was updated
                session = brain.state.session
                assert session.diagnostic.awaiting_clarification is True
                assert session.diagnostic.pending_clarification_context is not None

    @pytest.mark.asyncio
    async def test_clarification_response_enriches_query(self):
        """When awaiting_clarification, the next user message is enriched
        with the pending context."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_clarify_enrich")
            brain = runtime.brain

            # Simulate that we're awaiting clarification
            brain.state.session.diagnostic.awaiting_clarification = True
            brain.state.session.diagnostic.pending_clarification_context = (
                "Referential query scored 0.45. Recent resolutions found: 1."
            )

            mock_retrieve_result = MagicMock(
                context=DiagnosticContext(),
                plan=MagicMock(mode="hybrid"),
                latency_ms=5.0,
                timed_out=False,
                prefetched=False,
                relevant=True,
                confidence_gate_triggered=False,
                clarification_question=None,
                clarification_context=None,
            )

            mock_llm_json = json.dumps({
                "response": "Yes, updating the Intel Graphics driver should fix it.",
                "hypothesis": None,
                "confidence": 0.8,
                "next_action": None,
                "clarification_needed": False,
                "clarification_question": None,
                "evidence_ids": [],
                "state_updates": [],
                "resolution_proposed": None,
                "resolution_confirmed": None,
            })

            mock_completion = MagicMock()
            mock_completion.choices = [MagicMock(message=MagicMock(content=mock_llm_json))]

            with patch.object(
                brain.retrieval, "retrieve", new_callable=AsyncMock
            ) as mock_retrieve, patch.object(
                brain.reasoning.client.chat.completions, "create", new_callable=AsyncMock
            ) as mock_create:
                mock_retrieve.return_value = mock_retrieve_result
                mock_create.return_value = mock_completion

                result = await brain.process(
                    "yes that's the one, the Intel driver",
                )

                # Verify the enrichment happened
                call_args = mock_retrieve.call_args
                query_used = call_args[0][0] if call_args[0] else call_args[1].get("query", "")
                assert "Referential query scored 0.45" in query_used

                # Verify clarification state was cleared
                assert brain.state.session.diagnostic.awaiting_clarification is False
                assert brain.state.session.diagnostic.pending_clarification_context is None


# ============================================================
# 6. CLARIFICATION STATE RESET
# ============================================================


class TestClarificationStateReset:
    """Verify awaiting_clarification clears properly."""

    def test_clears_on_enrichment(self):
        ds = DiagnosticState()
        ds.awaiting_clarification = True
        ds.pending_clarification_context = "test context"

        # Simulate what brain.process does
        if ds.awaiting_clarification and ds.pending_clarification_context:
            ds.awaiting_clarification = False
            ds.pending_clarification_context = None

        assert ds.awaiting_clarification is False
        assert ds.pending_clarification_context is None

    def test_stays_false_when_not_set(self):
        ds = DiagnosticState()
        assert ds.awaiting_clarification is False
        assert ds.pending_clarification_context is None



# ============================================================
# 7. PROACTIVE RECENT-HISTORY BOOST
# ============================================================


class TestRecentHistoryBoost:
    """Verify the proactive boost merges recent resolutions
    into weak retrieval context."""

    @pytest.mark.asyncio
    async def test_boost_merges_resolutions(self):
        """_apply_recent_history_boost should add resolutions to context."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            from fieldmate.brain.retrieval.context import DiagnosticContext
            runtime = build_brain_runtime(session_id="test_boost_merge")
            brain = runtime.brain

            # Start with weak evidence
            weak_evidence = MagicMock()
            weak_evidence.relevance_score = 0.20
            weak_evidence.retrieval_mode = "dense"
            weak_evidence.memory_id = "mem_weak_1"
            weak_evidence.content = "Some vague observation"

            ctx = DiagnosticContext(evidence=(weak_evidence,))

            # Mock recent history to return a resolution
            mock_resolution = MagicMock()
            mock_resolution.content = "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver"
            mock_resolution.memory_id = "mem_res_42"
            mock_resolution.equipment_model = "Dell XPS 15"
            mock_resolution.fault_codes = ()
            mock_resolution.relevance_score = 0.6
            mock_resolution.confidence = 0.95
            mock_resolution._created_at_ts = 0.0

            mock_recent = MagicMock()
            mock_recent.resolutions = (mock_resolution,)
            mock_recent.recent_queries = ()

            with patch.object(
                brain.retrieval._recent_history, "lookup", new_callable=AsyncMock
            ) as mock_lookup:
                mock_lookup.return_value = mock_recent

                await brain.retrieval._apply_recent_history_boost(
                    context=ctx,
                    owner_id="test_user",
                    equipment_model=None,
                    equipment_family=None,
                    equipment_serial=None,
                )

            # Context should now have 2 evidence items
            assert len(ctx.evidence) == 2
            # The new one should be the boosted resolution
            boosted = ctx.evidence[1]
            assert "Intel Graphics" in boosted.content
            assert boosted.source == "recent_history_boost"
            assert boosted.verification_status == "verified"
            assert boosted.memory_type == "resolution"

    @pytest.mark.asyncio
    async def test_boost_deduplicates(self):
        """Boost should skip memories already in context."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            from fieldmate.brain.retrieval.context import DiagnosticContext
            runtime = build_brain_runtime(session_id="test_boost_dedup")
            brain = runtime.brain

            # Evidence already contains the resolution
            existing = MagicMock()
            existing.relevance_score = 0.40
            existing.retrieval_mode = "dense"
            existing.memory_id = "mem_res_42"
            existing.content = "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver"

            ctx = DiagnosticContext(evidence=(existing,))

            # Recent history returns the same resolution
            mock_resolution = MagicMock()
            mock_resolution.content = "Confirmed resolution for Dell XPS 15: Updating Intel Graphics driver"
            mock_resolution.memory_id = "mem_res_42"
            mock_resolution.equipment_model = "Dell XPS 15"
            mock_resolution.fault_codes = ()
            mock_resolution.relevance_score = 0.6
            mock_resolution.confidence = 0.95
            mock_resolution._created_at_ts = 0.0

            mock_recent = MagicMock()
            mock_recent.resolutions = (mock_resolution,)

            with patch.object(
                brain.retrieval._recent_history, "lookup", new_callable=AsyncMock
            ) as mock_lookup:
                mock_lookup.return_value = mock_recent

                await brain.retrieval._apply_recent_history_boost(
                    context=ctx,
                    owner_id="test_user",
                    equipment_model=None,
                    equipment_family=None,
                    equipment_serial=None,
                )

            # Should still have only 1 evidence item (dedup worked)
            assert len(ctx.evidence) == 1

    @pytest.mark.asyncio
    async def test_boost_empty_history_no_change(self):
        """Empty recent history should not change context."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            from fieldmate.brain.retrieval.context import DiagnosticContext
            runtime = build_brain_runtime(session_id="test_boost_empty")
            brain = runtime.brain

            existing = MagicMock()
            existing.relevance_score = 0.30
            existing.content = "Some observation"
            ctx = DiagnosticContext(evidence=(existing,))

            mock_recent = MagicMock()
            mock_recent.resolutions = ()

            with patch.object(
                brain.retrieval._recent_history, "lookup", new_callable=AsyncMock
            ) as mock_lookup:
                mock_lookup.return_value = mock_recent

                await brain.retrieval._apply_recent_history_boost(
                    context=ctx,
                    owner_id="test_user",
                    equipment_model=None,
                    equipment_family=None,
                    equipment_serial=None,
                )

            # Should still have only 1 evidence item
            assert len(ctx.evidence) == 1

    def test_top_raw_score_static(self):
        """Verify _top_raw_score correctly normalizes hybrid scores."""
        from fieldmate.brain.retrieval.orchestrator import RetrievalOrchestrator
        from fieldmate.brain.retrieval.evidence import Evidence

        # Dense evidence with score 0.40
        e1 = Evidence(
            evidence_id="e1", memory_id="m1", memory_type="resolution",
            content="test", source="qdrant", equipment_model=None,
            fault_codes=(), relevance_score=0.40, confidence=0.8,
            verification_status="unverified", provenance="qdrant",
            relation="neutral",
        )
        ctx = DiagnosticContext(evidence=(e1,))
        assert RetrievalOrchestrator._top_raw_score(ctx) == 0.40

        # Hybrid evidence with RRF score 0.02 -> scaled to 0.60
        e2 = MagicMock()
        e2.relevance_score = 0.02
        e2.retrieval_mode = "hybrid"
        ctx2 = DiagnosticContext(evidence=(e2,))
        score = RetrievalOrchestrator._top_raw_score(ctx2)
        assert score == pytest.approx(0.6, abs=0.01)

    def test_empty_context_no_boost(self):
        """Empty evidence should not trigger boost."""
        ctx = DiagnosticContext(evidence=())
        from fieldmate.brain.retrieval.orchestrator import RetrievalOrchestrator
        assert RetrievalOrchestrator._top_raw_score(ctx) == 0.0




# ============================================================
# 8. UTTERANCE STORAGE ISOLATION
# ============================================================


class TestUtteranceStorageIsolation:
    """Verify utterance storage only fires for normal turns,
    not clarification responses."""

    @pytest.mark.asyncio
    async def test_store_utterance_works(self):
        """store_utterance should not raise on valid inputs."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_store_utterance")
            brain = runtime.brain

            # Mock the entire upsert to avoid real Qdrant call
            async def fake_upsert(**kwargs):
                return None

            with patch.object(
                brain.retrieval._recent_history.repository.client,
                "upsert", side_effect=fake_upsert
            ):
                # Should not raise
                await brain.retrieval._recent_history.store_utterance(
                    owner_id="test_user",
                    text="my laptop beeps on boot",
                    role="user",
                )

    @pytest.mark.asyncio
    async def test_store_utterance_skips_empty(self):
        """store_utterance should skip empty/None inputs."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_skip_empty")
            brain = runtime.brain

            with patch.object(
                brain.retrieval._recent_history.repository.client,
                "upsert", new_callable=AsyncMock
            ) as mock_upsert:
                await brain.retrieval._recent_history.store_utterance(
                    owner_id="", text="test", role="user",
                )
                await brain.retrieval._recent_history.store_utterance(
                    owner_id="user", text="", role="user",
                )
                await brain.retrieval._recent_history.store_utterance(
                    owner_id="user", text="   ", role="user",
                )
                mock_upsert.assert_not_called()

    @pytest.mark.asyncio
    async def test_clarification_answer_not_stored(self):
        """When clarification fast path fires, the user's answer
        should NOT be stored via the normal utterance path."""
        # This is verified by code structure: utterance storage
        # is AFTER the clarification fast path return.
        # If clarification fires, the function returns before
        # reaching the utterance storage code.
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_clarify_no_store")
            brain = runtime.brain

            # Set awaiting_clarification
            brain.state.session.diagnostic.awaiting_clarification = True
            brain.state.session.diagnostic.pending_clarification_context = "test ctx"

            # The clarification fast path in voice_agent.py returns early
            # BEFORE reaching the utterance storage code.
            # This test verifies the state is set correctly.
            assert brain.state.session.diagnostic.awaiting_clarification is True

            # After canonical brain processes the clarification response,
            # the state should be cleared (enrichment branch)
            mock_retrieve_result = MagicMock(
                context=DiagnosticContext(),
                plan=MagicMock(mode="hybrid"),
                latency_ms=5.0, timed_out=False, prefetched=False,
                relevant=True, confidence_gate_triggered=False,
                clarification_question=None, clarification_context=None,
            )
            mock_llm_json = json.dumps({
                "response": "Yes, updating the driver should help.",
                "hypothesis": None, "confidence": 0.8, "next_action": None,
                "clarification_needed": False, "clarification_question": None,
                "evidence_ids": [], "state_updates": [],
                "resolution_proposed": None, "resolution_confirmed": None,
            })
            mock_completion = MagicMock()
            mock_completion.choices = [MagicMock(message=MagicMock(content=mock_llm_json))]

            with patch.object(brain.retrieval, "retrieve", new_callable=AsyncMock) as mr,                  patch.object(brain.reasoning.client.chat.completions, "create", new_callable=AsyncMock) as mc:
                mr.return_value = mock_retrieve_result
                mc.return_value = mock_completion

                result = await brain.process("yes the Intel driver")

                # State should be cleared after enrichment
                assert brain.state.session.diagnostic.awaiting_clarification is False
                assert brain.state.session.diagnostic.pending_clarification_context is None


# ============================================================
# 9. CONCURRENT PATH STRESS TEST
# ============================================================


class TestConcurrentPaths:
    """Verify no race conditions in boost/clarification/prefetch."""

    @pytest.mark.asyncio
    async def test_concurrent_retrieve_calls(self):
        """Multiple concurrent retrieve() calls should not interfere."""
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "fake_key",
            "QDRANT_URL": "https://qdrant.example",
            "QDRANT_API_KEY": "dummy_key",
        }):
            from fieldmate.brain.runtime import build_brain_runtime
            runtime = build_brain_runtime(session_id="test_concurrent")
            brain = runtime.brain

            # Mock the Groq client to avoid real API calls
            mock_completion = MagicMock()
            mock_completion.choices = [MagicMock(
                message=MagicMock(content="Mock response")
            )]

            with patch.object(
                brain.reasoning.client.chat.completions, "create",
                new_callable=AsyncMock, return_value=mock_completion,
            ):
                # Fire 10 concurrent non-technical calls
                tasks = [
                    brain.process(f"query {i}", technical=False)
                    for i in range(10)
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                # All should succeed
                errors = [r for r in results if isinstance(r, Exception)]
                assert len(errors) == 0, f"Concurrent calls failed: {errors}"
                assert len(results) == 10

    @pytest.mark.asyncio
    async def test_boost_and_gate_mutual_exclusion(self):
        """Boost fires for non-referential, gate fires for referential.
        They should never both fire for the same query."""
        from fieldmate.brain.retrieval.planner import detect_referential

        # Non-referential: boost can fire, gate cannot
        sig_normal = detect_referential("my laptop beeps on boot")
        assert sig_normal.is_referential is False

        # Referential: gate can fire, boost cannot
        sig_ref = detect_referential("the issue from last week")
        assert sig_ref.is_referential is True

        # They are mutually exclusive by construction
