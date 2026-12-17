import random

import numpy as np

from arsynth.negatives import blocked_chunks, mine, pick_negatives

CFG = {"num_negatives": 2, "range_min": 0, "range_max": None, "relative_margin": 0.05}


def test_blocked_chunks_are_source_and_neighbours():
    ids = ["d1-0", "d1-1", "d1-2", "d2-0"]
    assert blocked_chunks(ids, "d1-1") == {"d1-0", "d1-1", "d1-2"}
    assert blocked_chunks(ids, "d1-0") == {"d1-0", "d1-1"}
    assert blocked_chunks(ids, "d2-0") == {"d2-0"}


def test_pick_negatives_margin_and_range():
    rng = random.Random(0)
    # index 0 is the positive (0.80); index 1 scores 0.79: too close, likely a false negative.
    scores = np.array([0.80, 0.79, 0.70, 0.60, 0.50, 0.40])
    assert pick_negatives(scores, 0, {0}, CFG, rng) == [2, 3]
    # range_min=2 skips the 2 best candidates (1 and 2) before the margin check.
    assert pick_negatives(scores, 0, {0}, {**CFG, "range_min": 2}, rng) == [3, 4]
    # range_max limits how far down the ranking we look.
    assert pick_negatives(scores, 0, {0}, {**CFG, "range_max": 2}, rng) == [2]
    # Blocked neighbours are never chosen.
    assert pick_negatives(scores, 0, {0, 2}, CFG, rng) == [3, 4]


def test_pick_negatives_random_is_reproducible():
    scores = np.array([0.9, 0.5, 0.4, 0.3, 0.2, 0.1])
    cfg = {**CFG, "sampling_strategy": "random"}
    first = pick_negatives(scores, 0, {0}, cfg, random.Random(7))
    assert first == pick_negatives(scores, 0, {0}, cfg, random.Random(7))
    assert len(first) == 2 and 0 not in first


def test_mine_end_to_end():
    chunks = [{"chunk_id": c} for c in ["a-0", "a-1", "b-0", "c-0"]]
    queries = [{"query_id": "q1", "chunk_id": "a-0"}, {"query_id": "q2", "chunk_id": "c-0"}]
    passage_vecs = np.eye(4)
    query_vecs = np.array([[0.9, 0.8, 0.5, 0.1], [0.0, 0.0, 0.0, 1.0]])
    records = list(mine(queries, chunks, query_vecs, passage_vecs, CFG))
    # q1: a-1 is a neighbour (blocked); b-0 and c-0 remain, best first.
    assert records[0]["negative_ids"] == ["b-0", "c-0"]
    assert records[0]["positive_score"] == 0.9
    # q2: every other passage scores 0, below the margin: still valid negatives.
    assert records[1]["negative_ids"] == ["a-0", "a-1"]
