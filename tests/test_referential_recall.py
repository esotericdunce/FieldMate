"""
Tests for the referential-recall system.

Covers:
  1. Referential query detection (temporal, demonstrative, again, short)
  2. Query expansion with recent history
  3. Recency-aware ranking in ContextIntelligence
  4. End-to-end: store resolution → referential query → retrieval
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fieldmate.brain.retrieval.planner import (
    ReferentialSignal,
    detect_referential,
    plan_retrieval,
    RetrievalMode,
)
from fieldmate.brain.retrieval.evidence import Evidence
from fieldmate.brain.retrieval.context_intelligence import ContextIntelligence
from fieldmate.brain.state.models import DiagnosticState


# ============================================================
# 1. REFERENTIAL QUERY DETECTION
# ============================================================


class TestReferentialDetection:
    """Test detect_referential() with various query patterns."""

    def test_temporal_few_days(self):
        signal = detect_referential("the driver issue I had a few days back")
        assert signal.is_referential is True
        assert "temporal" in signal.signals
        assert signal.temporal_window_days == 7

    def test_temporal_last_week(self):
        signal = detect_referential("that thing from last week")
        assert signal.is_referential is True
        assert "temporal" in signal.signals
        assert signal.temporal_window_days == 7

    def test_temporal_yesterday(self):
        signal = detect_referential("the fix from yesterday")
        assert signal.is_referential is True
        assert "temporal" in signal.signals
        assert signal.temporal_window_days == 2

    def test_demonstrative_reference(self):
        signal = detect_referential("that fix you gave me")
        assert signal.is_referential is True
        assert "demonstrative" in signal.signals

    def test_again_pattern(self):
        signal = detect_referential("same issue happening again")
        assert signal.is_referential is True
        assert "again_pattern" in signal.signals

    def test_combined_signals(self):
        signal = detect_referential("that driver issue from last week keeps coming back")
        assert signal.is_referential is True
        assert len(signal.signals) >= 2
        assert signal.confidence >= 0.85

    def test_normal_query_not_referential(self):
        signal = detect_referential("my laptop keeps beeping on boot")
        assert signal.is_referential is False

    def test_short_query_with_tech_term(self):
        signal = detect_referential("driver problem")
        assert signal.is_referential is True
        assert "short_query" in signal.signals
        assert signal.confidence >= 0.6

    def test_empty_query(self):
        signal = detect_referential("")
        assert signal.is_referential is False

    def test_long_descriptive_query(self):
        signal = detect_referential(
            "Dell XPS 15 showing blue screen with WHEA_UNCORRECTABLE_ERROR after Windows update"
        )
        assert signal.is_referential is False


# ============================================================
# 2. PLAN ROUTING
# ============================================================


class TestPlanRouting:
    """Test that referential queries route to HYBRID mode."""

    def test_referential_routes_to_hybrid(self):
        plan = plan_retrieval(
            "the driver issue from last week",
            is_referential=True,
        )
        assert plan.mode == RetrievalMode.HYBRID
        assert "referential" in plan.reason

    def test_normal_query_not_hybrid(self):
        plan = plan_retrieval(
            "my laptop keeps beeping on boot",
            is_referential=False,
        )
        assert plan.mode != RetrievalMode.HYBRID or "referential" not in plan.reason


# ============================================================
# 3. RECENCY RANKING
# ============================================================


class TestRecencyRanking:
    """Test that recent memories score higher in ContextIntelligence."""

    def test_recent_memory_scored_higher(self):
        ci = ContextIntelligence()

        now = time.time()

        recent = Evidence(
            evidence_id="ev_recent",
            memory_id="mem_recent",
            memory_type="resolution",
            content="Updated Intel Graphics driver",
            source="qdrant",
            equipment_model="Dell XPS 15",
            fault_codes=(),
            relevance_score=0.7,
            confidence=0.9,
            verification_status="verified",
            provenance="qdrant_dense",
            relation="supporting",
            _created_at_ts=now - 3600,  # 1 hour ago
        )

        old = Evidence(
            evidence_id="ev_old",
            memory_id="mem_old",
            memory_type="resolution",
            content="Updated Intel Graphics driver",
            source="qdrant",
            equipment_model="Dell XPS 15",
            fault_codes=(),
            relevance_score=0.7,
            confidence=0.9,
            verification_status="verified",
            provenance="qdrant_dense",
            relation="supporting",
            _created_at_ts=now - 86400 * 30,  # 30 days ago
        )

        recent_score = ci._score_evidence(recent, state=None)
        old_score = ci._score_evidence(old, state=None)

        assert recent_score > old_score, (
            f"Recent score ({recent_score}) should be > old score ({old_score})"
        )

    def test_recency_does_not_override_relevance(self):
        ci = ContextIntelligence()

        now = time.time()

        # Highly relevant old memory
        very_relevant_old = Evidence(
            evidence_id="ev_vr_old",
            memory_id="mem_vr_old",
            memory_type="resolution",
            content="Confirmed fix for WHEA_UNCORRECTABLE_ERROR",
            source="qdrant",
            equipment_model="Dell XPS 15",
            fault_codes=("WHEA_UNCORRECTABLE_ERROR",),
            relevance_score=0.95,
            confidence=0.95,
            verification_status="verified",
            provenance="qdrant_dense",
            relation="supporting",
            _created_at_ts=now - 86400 * 60,  # 60 days ago
        )

        # Barely relevant recent memory
        barely_relevant_recent = Evidence(
            evidence_id="ev_br_recent",
            memory_id="mem_br_recent",
            memory_type="resolution",
            content="Battery replacement for Dell XPS 15",
            source="qdrant",
            equipment_model="Dell XPS 15",
            fault_codes=(),
            relevance_score=0.3,
            confidence=0.5,
            verification_status="candidate",
            provenance="qdrant_dense",
            relation="neutral",
            _created_at_ts=now - 3600,  # 1 hour ago
        )

        vr_score = ci._score_evidence(very_relevant_old, state=None)
        br_score = ci._score_evidence(barely_relevant_recent, state=None)

        # The very relevant old memory should still score higher
        # because relevance score dominates
        assert vr_score > br_score, (
            f"Very relevant old ({vr_score}) should beat barely relevant recent ({br_score})"
        )


# ============================================================
# 4. EVIDENCE CREATED_AT PARSING
# ============================================================


class TestEvidenceCreatedAt:
    """Test that _created_at_ts is correctly parsed from Qdrant payload."""

    def test_iso_timestamp_parsed(self):
        from fieldmate.brain.retrieval.evidence import normalize_evidence

        now_iso = "2026-08-30T10:00:00Z"
        point = MagicMock()
        point.id = "test_point"
        point.score = 0.8
        point.payload = {
            "content": "Test resolution",
            "memory_id": "mem_test",
            "memory_type": "resolution",
            "equipment_model": "Dell XPS 15",
            "fault_codes": [],
            "confidence": 0.9,
            "status": "verified",
            "created_at": now_iso,
        }

        result = normalize_evidence([point], retrieval_mode="dense")
        assert len(result) == 1
        assert result[0]._created_at_ts > 0

    def test_integer_timestamp_parsed(self):
        from fieldmate.brain.retrieval.evidence import normalize_evidence

        now_int = int(time.time()) - 3600  # 1 hour ago
        point = MagicMock()
        point.id = "test_point2"
        point.score = 0.8
        point.payload = {
            "content": "Test resolution 2",
            "memory_id": "mem_test2",
            "memory_type": "resolution",
            "equipment_model": "Dell XPS 15",
            "fault_codes": [],
            "confidence": 0.9,
            "status": "verified",
            "created_at": now_int,
        }

        result = normalize_evidence([point], retrieval_mode="dense")
        assert len(result) == 1
        assert result[0]._created_at_ts == float(now_int)
