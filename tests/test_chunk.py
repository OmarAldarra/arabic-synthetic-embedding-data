from arsynth.chunk import (
    chunk_documents,
    make_token_counter,
    sentence_chunker,
    split_long_sentence,
    split_sentences,
)

count = make_token_counter("words")  # 1 token = 1 word, so tests need no download


def test_split_sentences_arabic_punctuation():
    text = "هذه جملة أولى. هل هذه ثانية؟ نعم؛ وهذه ثالثة"
    assert split_sentences(text) == ["هذه جملة أولى.", "هل هذه ثانية؟", "نعم؛", "وهذه ثالثة"]


def test_short_text_is_one_chunk():
    text = "الرياض عاصمة السعودية. وهي أكبر مدنها."
    assert sentence_chunker(text, max_tokens=50, overlap_tokens=5, count=count) == [text]


def test_chunks_respect_max_tokens_and_keep_sentences_whole():
    sentences = [f"هذه هي الجملة رقم {i}." for i in range(20)]  # 5 words each
    chunks = sentence_chunker(" ".join(sentences), max_tokens=12, overlap_tokens=0, count=count)
    assert all(count(c) <= 12 for c in chunks)
    assert " ".join(chunks) == " ".join(sentences)  # nothing lost, no sentence cut


def test_overlap_repeats_last_sentence():
    sentences = [f"هذه هي الجملة رقم {i}." for i in range(6)]
    chunks = sentence_chunker(" ".join(sentences), max_tokens=12, overlap_tokens=5, count=count)
    assert chunks[0].endswith(sentences[1])
    assert chunks[1].startswith(sentences[1])


def test_heading_moves_to_next_chunk():
    text = "جملة أولى طويلة نسبيا هنا.\n\nالمناخ\n\nالمناخ حار صيفا ومعتدل شتاء."
    chunks = sentence_chunker(text, max_tokens=6, overlap_tokens=0, count=count)
    assert chunks == ["جملة أولى طويلة نسبيا هنا.", "المناخ\n\nالمناخ حار صيفا ومعتدل شتاء."]


def test_long_sentence_is_cut_between_words():
    sentence = " ".join(["كلمة"] * 25)
    assert [count(p) for p in split_long_sentence(sentence, 10, count)] == [10, 10, 5]


def test_chunk_documents_ids_and_min_chars():
    docs = [{"doc_id": "d1", "title": "ت", "text": "جملة أولى هنا. جملة ثانية هنا. قصيرة."}]
    cfg = {"max_tokens": 3, "overlap_tokens": 0, "min_chars": 10}
    chunks = list(chunk_documents(docs, cfg, count))
    assert [c["chunk_id"] for c in chunks] == ["d1-0", "d1-1"]  # "قصيرة." dropped
    assert chunks[0] == {"chunk_id": "d1-0", "doc_id": "d1", "title": "ت",
                         "text": "جملة أولى هنا.", "n_tokens": 3}


def test_never_exceeds_max_tokens_with_headings_and_long_sentences():
    text = "عن المملكة\n\nلمحة طبيعية\n\n" + " ".join(["كلمة"] * 40) + "."
    chunks = sentence_chunker(text, max_tokens=25, overlap_tokens=8, count=count)
    assert all(count(c) <= 25 for c in chunks)
