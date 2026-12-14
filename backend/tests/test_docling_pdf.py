import pytest

docling_core = pytest.importorskip("docling_core")

from docling_core.types.doc import DoclingDocument, TableCell, TableData

from app.docling_pdf import (
    JUNK_HEADING_RE,
    SCI_EXPONENT_RE,
    LayoutEntry,
    clean_description,
    find_decorative,
    continues_paragraph,
    find_panel_groups,
    is_numbered_heading,
    norm_title,
    table_to_markdown,
)
from app.hierarchy import build_chunks, embedding_text, parse_markdown, split_paragraphs


def _cell(text, row, col, row_span=1, col_span=1, header=False):
    return TableCell(
        text=text, row_span=row_span, col_span=col_span, column_header=header,
        start_row_offset_idx=row, end_row_offset_idx=row + row_span,
        start_col_offset_idx=col, end_col_offset_idx=col + col_span,
    )


def test_merged_header_table_is_flattened():
    cells = [
        _cell("Model", 0, 0, row_span=2, header=True),
        _cell("BLEU", 0, 1, col_span=2, header=True),
        _cell("EN-DE", 1, 1, header=True),
        _cell("EN-FR", 1, 2, header=True),
        _cell("ByteNet", 2, 0), _cell("23.75", 2, 1), _cell("", 2, 2),
        _cell("Transformer | big", 3, 0), _cell("28.4", 3, 1), _cell("41.8", 3, 2),
    ]
    doc = DoclingDocument(name="t")
    table = doc.add_table(data=TableData(num_rows=4, num_cols=3, table_cells=cells))
    md = table_to_markdown(table, doc).split("\n")
    assert md[0] == "| Model | BLEU / EN-DE | BLEU / EN-FR |"
    assert md[1] == "|---|---|---|"
    assert md[2] == "| ByteNet | 23.75 |  |"
    assert md[3] == "| Transformer \\| big | 28.4 | 41.8 |"


def test_title_normalization_and_junk():
    assert norm_title("Chapter 2 A Tale of Two Values") == norm_title("A TALE OF TWO VALUES")
    assert norm_title("PART II Starting with the Bricks") == norm_title("II STARTING WITH THE BRICKS")
    for junk in ("Click here to view code image", "point.h", "Main.java"):
        assert JUNK_HEADING_RE.match(junk)
    assert not JUNK_HEADING_RE.match("Dependency Inversion")


def test_atomic_blocks_survive_parsing_and_chunking():
    code = "\n".join(f"    line_{i} = compute({i})  # step" for i in range(60))
    table = "| A | B |\n|---|---|\n" + "\n".join(f"| row {i} | value {i} |" for i in range(120))
    md = (
        "## 1 Introduction\n\nIntro text.\n\n"
        "```python\n# not a heading\n1. not a list\n\n" + code + "\n```\n\n"
        + table + "\n\n"
        "$$ \\frac{QK^T}{\\sqrt{d_k}} $$\n\n"
        "![Figure 1: Arch](figure://6f1c0b5e-0000-4000-8000-000000000001/figure_1.png)\n\n"
        "## 2 Background\n\nMore."
    )
    root = parse_markdown(md, "paper")
    assert [n.display() for n in root.children] == ["1. Introduction", "2. Background"]
    intro = root.children[0]
    assert "# not a heading" in intro.own_text and "    line_5 = compute(5)" in intro.own_text
    chunks = build_chunks(root, max_chars=1500, overlap=1)
    bodies = [c.content for c in chunks if c.node is intro]
    code_chunks = [b for b in bodies if "```python" in b]
    assert len(code_chunks) == 1 and code_chunks[0].count("```") == 2
    table_chunks = [b for b in bodies if "| row" in b]
    assert len(table_chunks) >= 2 and all("| A | B |\n|---|---|" in b for b in table_chunks)
    assert sum(b.count("| row ") for b in table_chunks) == 120
    assert any("$$ \\frac{QK^T}{\\sqrt{d_k}} $$" in b for b in bodies)
    emb = embedding_text("paper", intro, bodies[-1])
    assert "figure://" not in emb


def test_split_paragraphs_keeps_fence_with_blank_lines():
    text = "Para one.\n\n```\nalpha\n\nbeta\n```\n\nPara two."
    parts = split_paragraphs(text, 10_000, 0)
    assert parts == [text]


def test_numbered_heading_detection():
    assert is_numbered_heading("3.2.2 Multi-Head Attention")
    assert is_numbered_heading("3.3 Position-wise Feed-Forward Networks")
    assert is_numbered_heading("4 Why Self-Attention")
    assert not is_numbered_heading("3 layers are stacked on top of each other.")
    assert not is_numbered_heading("2017 Conference on Neural Information Processing Systems")
    assert not is_numbered_heading("12 heads were used in the base model and the results are shown in Table 3 below for clarity")


def test_scientific_exponent_restored():
    assert SCI_EXPONENT_RE.sub(r"\g<1>10^\2", "| 2.3 · 1019 | 1.0 · 1020 |") == "| 2.3 · 10^19 | 1.0 · 10^20 |"
    assert SCI_EXPONENT_RE.sub(r"\g<1>10^\2", "| 1020 | 10 |") == "| 1020 | 10 |"


def _nips_figure2_entries():
    # Page 4 of "Attention Is All You Need" as Docling reports it (top-left origin, points): the left panel's
    # title is a separate section_header, each panel is its own picture, only the right one has the caption.
    return [
        LayoutEntry("other", 3, (108, 703, 504, 723)),          # "...We compute the dot products of the"
        LayoutEntry("label", 4, (148, 72, 266, 81)),            # "Scaled Dot-Product Attention" (panel title)
        LayoutEntry("picture", 4, (174, 94, 240, 219)),         # left panel
        LayoutEntry("picture", 4, (347, 71, 467, 238), captions=1),  # right panel
        LayoutEntry("skip", 4, (108, 276, 504, 295)),           # "Figure 2: (left) ... (right) ..."
        LayoutEntry("other", 4, (108, 314, 504, 341)),          # "query with all keys, ..."
    ]


def test_side_by_side_panels_form_one_figure_with_their_title():
    assert find_panel_groups(_nips_figure2_entries()) == [([2, 3], [1])]


def test_separately_captioned_pictures_stay_apart():
    entries = _nips_figure2_entries()
    entries[2].captions = 1
    assert find_panel_groups(entries) == []


def test_margin_heading_above_figure_is_not_absorbed():
    entries = _nips_figure2_entries()
    entries[1] = LayoutEntry("label", 4, (108, 72, 180, 81))  # a short heading at the left margin
    assert find_panel_groups(entries) == [([2, 3], [])]


def test_body_text_between_pictures_breaks_the_group():
    entries = _nips_figure2_entries()
    entries.insert(3, LayoutEntry("other", 4, (108, 230, 504, 260)))
    assert find_panel_groups(entries) == []


LETTER = {n: (612.0, 792.0) for n in range(1, 6)}


def test_real_figures_are_not_decorative():
    assert find_decorative(_nips_figure2_entries(), LETTER) == set()


def test_small_icon_is_decorative():
    entries = [LayoutEntry("picture", 2, (100, 300, 142, 342)), LayoutEntry("picture", 2, (100, 400, 142, 442), captions=1)]
    assert find_decorative(entries, LETTER) == {0}


def test_picture_inside_header_band_is_decorative():
    entries = [LayoutEntry("picture", 1, (450, 20, 580, 58)), LayoutEntry("picture", 1, (100, 20, 500, 400))]
    assert find_decorative(entries, LETTER) == {0}


def test_logo_repeated_across_pages_is_decorative():
    entries = [
        LayoutEntry("picture", 1, (72, 100, 322, 167)),
        LayoutEntry("other", 1, (72, 200, 540, 400)),
        LayoutEntry("picture", 3, (200, 500, 450, 567)),
        LayoutEntry("picture", 4, (72, 100, 400, 300)),
    ]
    assert find_decorative(entries, LETTER) == {0, 2}


def test_large_same_size_figures_on_two_pages_are_kept():
    entries = [LayoutEntry("picture", 1, (72, 100, 540, 500)), LayoutEntry("picture", 2, (72, 100, 540, 500))]
    assert find_decorative(entries, LETTER) == set()


def test_paragraph_continuation_across_float():
    assert continues_paragraph("We compute the dot products of the", "query with all keys, divide each by √dk.")
    assert not continues_paragraph("This ends a sentence.", "lowercase start after a full stop")
    assert not continues_paragraph("Các trường hợp sau đây", "a) Trường hợp thứ nhất")
    assert not continues_paragraph("## 3.2 Attention", "query with all keys")
    assert not continues_paragraph("An unfinished line", "Capitalised new paragraph")


def test_description_markdown_headings_removed():
    raw = "# Figure Description\n\nThis **diagram** shows\nthe attention pipeline."
    assert clean_description(raw) == "This diagram shows the attention pipeline."


def _doc_with_text(paragraphs, pictures=0):
    from docling_core.types.doc import DocItemLabel

    doc = DoclingDocument(name="t")
    for _ in range(pictures):
        doc.add_picture()
    for p in paragraphs:
        doc.add_text(label=DocItemLabel.TEXT, text=p)
    return doc


class _FakeConverter:
    def __init__(self, doc):
        self.doc, self.calls = doc, 0

    def convert(self, path):
        self.calls += 1
        return type("R", (), {"document": self.doc})()


def test_text_fallback_decision():
    from app.docling_pdf import needs_text_fallback

    assert needs_text_fallback(0, 32000)
    assert needs_text_fallback(5000, 32000)
    assert not needs_text_fallback(30000, 32000)
    assert not needs_text_fallback(0, 200)


def test_document_text_chars_ignores_pictures_and_counts_tables():
    from app.docling_pdf import document_text_chars

    doc = _doc_with_text(["Hello world", "Second paragraph."], pictures=3)
    doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[_cell("abc", 0, 0)]))
    assert document_text_chars(doc) == len("Helloworld") + len("Secondparagraph.") + 3


@pytest.mark.parametrize("pypdfium_text,expected_backend", [(["Body text " * 300], "pypdfium"), ([], "docling_parse")])
def test_pdf_falls_back_to_pypdfium_when_text_is_lost(monkeypatch, tmp_path, pypdfium_text, expected_backend):
    from app import docling_pdf

    figures_only = _doc_with_text([], pictures=5)
    fakes = {"docling_parse": _FakeConverter(figures_only), "pypdfium": _FakeConverter(_doc_with_text(pypdfium_text))}
    monkeypatch.setattr(docling_pdf, "_get_converter", lambda do_ocr, backend="docling_parse": fakes[backend])
    monkeypatch.setattr(docling_pdf, "text_layer_chars", lambda path: 3000)
    stats = docling_pdf.ConversionStats()
    doc = docling_pdf._convert_pdf(tmp_path / "x.pdf", False, stats)
    assert doc is fakes[expected_backend].doc
    assert fakes["pypdfium"].calls == 1 and stats.notes


def test_pdf_with_good_text_is_converted_once(monkeypatch, tmp_path):
    from app import docling_pdf

    good = _FakeConverter(_doc_with_text(["x" * 2900]))
    alt = _FakeConverter(_doc_with_text(["y" * 3000]))
    monkeypatch.setattr(docling_pdf, "_get_converter", lambda do_ocr, backend="docling_parse": good if backend == "docling_parse" else alt)
    monkeypatch.setattr(docling_pdf, "text_layer_chars", lambda path: 3000)
    assert docling_pdf._convert_pdf(tmp_path / "x.pdf", False, docling_pdf.ConversionStats()) is good.doc
    assert alt.calls == 0


def test_reading_order_text_fixes_span_order():
    from app.docling_pdf import reading_order_text

    words = [(382, 629, 450, 659, "You"), (455, 629, 558, 659, "improperly"), (709, 629, 740, 659, "to"),
             (745, 629, 780, 659, "the"), (785, 629, 860, 659, "vector"), (865, 629, 965, 659, "database"),
             (558, 629, 640, 659, "ingested"), (645, 629, 709, 659, "data")]
    assert reading_order_text(words) == "You improperly ingested data to the vector database"
    two_lines = [(10, 40, 50, 60, "second"), (10, 10, 50, 30, "first")]
    assert reading_order_text(two_lines) == "first second"


def test_split_heading_fragments_are_merged():
    from app.docling_pdf import merge_split_headings

    heads = [
        ("Set correct", 15, (1212, 550, 1341, 580)),
        ("Introduce re-ranking:", 15, (1553, 550, 1792, 580)),
        ("hyperparameters:", 15, (1212, 584, 1410, 614)),
        ("Problem", 16, (100, 100, 200, 130)),
    ]
    assert merge_split_headings(heads) == {2: 0}
    stacked = [("3 Model Architecture", 1, (50, 100, 300, 120)), ("Overview", 1, (50, 124, 200, 144))]
    assert merge_split_headings(stacked) == {}


def test_printed_toc_is_read_from_text(tmp_path):
    import pymupdf

    from app.docling_pdf import read_printed_toc

    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Cover")
    toc_page = pdf.new_page()
    for i, line in enumerate(["Introduction", "03", "Why evaluate?", "04", "Working with datasets", "18",
                              "Table of Contents"]):
        toc_page.insert_text((72, 72 + 20 * i), line)
    for _ in range(18):
        pdf.new_page()
    path = tmp_path / "deck.pdf"
    pdf.save(path)
    assert read_printed_toc(path) == [(1, "Introduction", 3), (1, "Why evaluate?", 4), (1, "Working with datasets", 18)]

    plain = pymupdf.open()
    plain.new_page().insert_text((72, 72), "Just a paragraph with the number\n12\nin it.")
    plain_path = tmp_path / "plain.pdf"
    plain.save(plain_path)
    assert read_printed_toc(plain_path) == []


def test_toc_matching_tolerates_suffixes_and_hyphens():
    from app.docling_pdf import match_toc, norm_title

    toc = {norm_title(t): (1, t) for t in ["Why your RAG system might be underperforming",
                                           "Evaluating a RAG application from End-to-End (E2E)", "Latency"]}
    heading = "Why your RAG system might be underperforming: problems and solutions"
    assert match_toc(heading, toc) == (1, heading)
    assert match_toc("Evaluating a RAG application from End to-End (E2E)", toc)[0] == 1
    assert match_toc("Latency", toc) == (1, "Latency")
    assert match_toc("Pick the right embedding model", toc) is None


def test_restructure_merges_labels_and_nests_colon_headings():
    from app.docling_pdf import restructure_headings

    blocks = ["# Guide", "## Underperforming", "intro",
              "### Problem", "### You might be embedding data incorrectly", "body 1",
              "### Solution", "### Pick the right embedding model", "body 2",
              "### Calibrate chunk size:", "tip", "### Problem", "### Retrieval is slow", "body 3"]
    assert restructure_headings(blocks) == [
        "# Guide", "## Underperforming", "intro",
        "### Problem: You might be embedding data incorrectly", "body 1",
        "### Solution: Pick the right embedding model", "body 2",
        "#### Calibrate chunk size:", "tip",
        "### Problem: Retrieval is slow", "body 3",
    ]
    single = ["## Abstract", "text", "## Methods:", "x"]
    assert restructure_headings(single) == ["## Abstract", "text", "### Methods:", "x"]
