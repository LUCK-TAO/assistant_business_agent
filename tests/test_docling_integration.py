"""Opt-in real Docling checks for the generated multi-format fixture set."""

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from app.document_parser import DoclingDocumentParser


FIXTURES = Path(__file__).parent / "fixtures" / "parsing"
RUN_REAL_PARSING = os.environ.get("RUN_DOCLING_INTEGRATION") == "1"


@pytest.mark.skipif(not RUN_REAL_PARSING, reason="set RUN_DOCLING_INTEGRATION=1")
def test_real_docling_fixtures_produce_searchable_blocks() -> None:
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    parser = DoclingDocumentParser()
    selected = os.environ.get("DOCLING_FIXTURE")

    for filename, expectation in manifest.items():
        if selected and filename != selected:
            continue
        parsed = parser.parse(uuid4(), filename, (FIXTURES / filename).read_bytes())
        searchable = "\n".join(
            part
            for block in parsed.blocks
            for part in (block.content, block.sheet_name or "", block.cell_range or "")
        )
        assert expectation["expected"].lower() in searchable.lower()
        assert parsed.parser_name == "docling"
        if filename.endswith((".pdf", ".pptx")):
            assert any(block.page_number for block in parsed.blocks)
        if filename.endswith(".pptx"):
            assert any(block.slide_number for block in parsed.blocks)
        if filename.endswith(".xlsx"):
            assert any(block.sheet_name for block in parsed.blocks)
            assert any(block.cell_range for block in parsed.blocks)
