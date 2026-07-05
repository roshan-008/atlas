from unittest.mock import MagicMock, patch

from atlas.ingest.proposal_reader import read_proposal


def test_read_markdown_proposal(tmp_path):
    p = tmp_path / "proposal.md"
    p.write_text("# My Proposal\n\nWe propose to study X.", encoding="utf-8")
    text = read_proposal(p)
    assert "We propose to study X." in text


def test_read_plain_text_proposal(tmp_path):
    p = tmp_path / "proposal.txt"
    p.write_text("plain text proposal", encoding="utf-8")
    assert read_proposal(p) == "plain text proposal"


def test_read_pdf_proposal_joins_page_text(tmp_path):
    p = tmp_path / "proposal.pdf"
    p.write_bytes(b"%PDF-1.4 fake")  # content irrelevant, PdfReader is mocked

    page1 = MagicMock()
    page1.extract_text.return_value = "page one text"
    page2 = MagicMock()
    page2.extract_text.return_value = "page two text"

    with patch("atlas.ingest.proposal_reader.pypdf.PdfReader") as mock_reader:
        mock_reader.return_value.pages = [page1, page2]
        text = read_proposal(p)

    assert text == "page one text\n\npage two text"


def test_read_pdf_handles_none_extract_text(tmp_path):
    p = tmp_path / "proposal.pdf"
    p.write_bytes(b"%PDF-1.4 fake")

    blank_page = MagicMock()
    blank_page.extract_text.return_value = None

    with patch("atlas.ingest.proposal_reader.pypdf.PdfReader") as mock_reader:
        mock_reader.return_value.pages = [blank_page]
        text = read_proposal(p)

    assert text == ""
