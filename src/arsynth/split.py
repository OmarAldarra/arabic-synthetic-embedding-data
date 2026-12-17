"""Assign every document to train, dev or test, so no document is shared between splits."""
import random


def assign_splits(doc_ids, ratios: dict[str, float], seed: int = 42) -> dict[str, str]:
    """Shuffle the documents with a fixed seed and cut the list by the ratios.

    Splitting by document (not by query) prevents leakage: questions about the same
    text never end up both in training and in evaluation.
    """
    docs = sorted(set(doc_ids))  # sorted first, so the result does not depend on input order
    random.Random(seed).shuffle(docs)
    names = list(ratios)
    total = sum(ratios.values())
    counts = [round(len(docs) * ratios[name] / total) for name in names]
    # Give every non-empty split at least one document when there are enough documents.
    if len(docs) >= len(names):
        for i, name in enumerate(names):
            if ratios[name] > 0 and counts[i] == 0:
                counts[i] = 1
    counts[0] = len(docs) - sum(counts[1:])  # rounding leftovers go to the first split (train)
    result, start = {}, 0
    for name, count in zip(names, counts, strict=True):
        for doc_id in docs[start : start + count]:
            result[doc_id] = name
        start += count
    return result
