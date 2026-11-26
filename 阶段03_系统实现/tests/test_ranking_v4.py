import pytest

from memory_system import MemoryStore


NOW = "2026-11-26T12:00:00Z"


class ControlledEmbedding:
    name = "controlled-ranking-test"

    def encode(self, text):
        return (1., 0.) if text.startswith("unrelated") else (0., 1.)

    def encode_query(self, text):
        return (1., 0.)


def test_route_blend_lifts_exact_identifier_over_cosine_only_candidate(tmp_path):
    with MemoryStore(tmp_path, embedder=ControlledEmbedding()) as store:
        distractor = store.write("u", "s", "unrelated workshop CS2027010", now=NOW)["id"]
        target = store.write("u", "s", "session CS202701", predicate="course", now=NOW)["id"]
        options = dict(now=NOW, as_of=NOW, enable_structure=False, top_k=1, token_budget=3000,
                       record_access=False)
        baseline = store.query("u", "s", "room CS202701", **options)
        reranked = store.query("u", "s", "room CS202701", route_weight=.65, **options)
        assert baseline["memories"][0]["id"] == distractor
        assert "ranking" not in baseline
        assert reranked["memories"][0]["id"] == target
        assert reranked["memories"][0]["score_components"]["relevance"] == pytest.approx(.65)


def test_gate_does_not_treat_graph_ancestry_as_direct_evidence(tmp_path):
    with MemoryStore(tmp_path, embedder=ControlledEmbedding()) as store:
        store.write("u", "s", "campus office", subject="mentor", predicate="office", object="A123", now=NOW)
        options = dict(now=NOW, as_of=NOW, entity="mentor", enable_semantic=False, enable_lexical=False)
        assert store.query("u", "s", "unobserved question", record_access=False, **options)["memories"]
        seq = store.snapshot().seq
        gated = store.query("u", "s", "unobserved question", min_evidence=.55, **options)
        assert gated["candidate_count"] == 1
        assert gated["ranking"]["max_direct_evidence"] == 0
        assert gated["ranking"]["evidence_gate_blocked"] is True
        assert gated["memories"] == []
        assert store.snapshot().seq == seq


def test_gate_uses_absolute_lexical_coverage_without_vector_route(tmp_path):
    with MemoryStore(tmp_path, embedder=ControlledEmbedding()) as store:
        target = store.write("u", "s", "unrelated course CS202701", now=NOW)["id"]
        options = dict(now=NOW, as_of=NOW, enable_semantic=False, enable_structure=False,
                       min_evidence=.7, record_access=False, token_budget=3000)
        blocked = store.query("u", "s", "course enrolment tutor deadline", **options)
        assert blocked["ranking"]["max_direct_evidence"] == pytest.approx(.25)
        assert blocked["ranking"]["evidence_gate_blocked"] is True
        assert blocked["memories"] == []
        supported = store.query("u", "s", "room CS202701", **options)
        assert supported["ranking"]["max_direct_evidence"] == 1
        assert supported["ranking"]["evidence_gate_blocked"] is False
        assert supported["memories"][0]["id"] == target


@pytest.mark.parametrize("opts", [{"route_weight": -1}, {"route_weight": float("nan")}, {"min_evidence": 2}])
def test_ranking_controls_reject_out_of_range_thresholds(tmp_path, opts):
    with MemoryStore(tmp_path) as store:
        with pytest.raises(ValueError):
            store.query("u", "s", "question", **opts)
