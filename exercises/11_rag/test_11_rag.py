import pytest

DOCS = ["nnU-Net uses the Adam optimizer with learning rate 3e-4",
        "Data augmentation: rotations, scaling, elastic deformations, gamma and mirroring",
        "CT images are clipped to the 0.5 and 99.5 percentiles and z-scored",
        "The optimizer optimizer optimizer is discussed at length in this long document about many other things too"]


def test_bm25_prefers_rare_terms_and_short_documents(target):
    scores = target.bm25_scores("adam optimizer", DOCS)
    assert scores.index(max(scores)) == 0
    assert scores[1] == 0 and scores[2] == 0
    assert target.bm25_scores("", DOCS) == [0, 0, 0, 0]


def test_bm25_matches_the_project_implementation(target):
    from rag.bm25 import BM25

    query = "elastic deformations mirroring"
    ours = target.bm25_scores(query, DOCS)
    theirs = BM25(DOCS).scores(query)
    assert ours.index(max(ours)) == theirs.index(max(theirs)) == 1


def test_rrf(target):
    assert target.rrf([["a", "b", "c"], ["b", "d", "a"]]) == ["b", "a", "d", "c"]
    assert target.rrf([["x", "y"], ["y", "x"]]) == ["x", "y"]  # tie: first appearance


def test_metrics(target):
    hit, mrr = target.hit_rate_and_mrr([["a", "b"], ["c", "d"], ["e", "f"]], ["b", "c", "z"], k=2)
    assert hit == pytest.approx(2 / 3) and mrr == pytest.approx((0.5 + 1) / 3)
    assert target.hit_rate_and_mrr([["a", "b", "c"]], ["c"], k=2) == (0.0, 0.0)
