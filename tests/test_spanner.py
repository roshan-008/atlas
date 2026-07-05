from atlas.ingest.spanner import spanify


def test_spanify_splits_paragraphs_and_sentences():
    text = "First sentence. Second sentence.\n\nSecond paragraph starts here."
    spans = spanify(text, doc_id="doc1", doc_type="paper")
    assert [s.text for s in spans] == [
        "First sentence.",
        "Second sentence.",
        "Second paragraph starts here.",
    ]


def test_spanify_ids_follow_doc_section_paragraph_sentence_format():
    text = "Only one sentence here."
    spans = spanify(text, doc_id="2401.12345", doc_type="paper", section="4")
    assert spans[0].span_id == "2401.12345:sec4:p0:s0"


def test_spanify_char_offsets_match_original_text():
    text = "First sentence. Second sentence.\n\nSecond paragraph starts here."
    spans = spanify(text, doc_id="doc1", doc_type="paper")
    for span in spans:
        loc = span.location
        assert text[loc.char_start : loc.char_end] == span.text


def test_spanify_doc_type_and_doc_id_propagate():
    spans = spanify("A single sentence.", doc_id="run:b3-r1", doc_type="run_artifact")
    assert spans[0].doc_id == "run:b3-r1"
    assert spans[0].doc_type == "run_artifact"


def test_spanify_empty_text_returns_no_spans():
    assert spanify("   \n\n  ", doc_id="doc1", doc_type="paper") == []
