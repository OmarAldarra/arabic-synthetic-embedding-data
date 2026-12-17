"""Arabic normalization used only for *comparing* texts (dedup, overlap), never for storing them."""
import re

DIACRITICS = re.compile("[\u064B-\u065F\u0670\u0640]")  # tashkeel and tatweel
PUNCT = re.compile(r"[^\w\s]")
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})

def normalize_for_matching(text: str) -> str:
    text = DIACRITICS.sub("", text or "")
    text = text.translate(LETTERS)
    text = PUNCT.sub(" ", text.lower())
    return " ".join(text.split())


# Common function words: they say nothing about whether a query copies a passage.
# Normalized like the text they are compared with (متى -> متي).
STOPWORDS = {
    normalize_for_matching(word)
    for word in (  # noqa: SIM905 - a word list is easier to read and edit as text
        "في من على الى عن مع ما ماذا متى كيف كم هل اين لماذا اي هو هي هم التي الذي الذين "
        "ذلك هذه هذا تلك و او ثم ان كان كانت يكون بين عند كل بعد قبل حتى لا لم لن قد"
    ).split()
}


def content_words(text: str) -> set[str]:
    """Normalized words without stopwords; a leading و (and) is removed: وعسير -> عسير."""
    words = set()
    for word in normalize_for_matching(text).split():
        if len(word) > 3 and word.startswith("و"):
            word = word[1:]
        if word not in STOPWORDS and len(word) > 1:
            words.add(word)
    return words


def lexical_overlap(query: str, passage: str) -> float:
    """Share of the query's content words that also appear in the passage (0 to 1)."""
    query_words = content_words(query)
    if not query_words:
        return 0.0
    return len(query_words & content_words(passage)) / len(query_words)
