"""Convert heterogeneous files into parser-independent document blocks."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol
from uuid import UUID

from app.chunking import blocks_from_text
from app.models import BoundingBox, DocumentBlock, DocumentBlockType


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".pptx", ".xlsx", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class ParsedDocument:
    blocks: list[DocumentBlock]
    parser_name: str
    page_count: int | None = None


class DocumentParser(Protocol):
    def parse(self, document_id: UUID, filename: str, content: bytes) -> ParsedDocument:
        """Parse one original file into normalized blocks."""


class DoclingDocumentParser:
    """Use native TXT parsing and Docling for PDF, Office files, and images."""

    def __init__(self) -> None:
        self._converter = None

    def parse(self, document_id: UUID, filename: str, content: bytes) -> ParsedDocument:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文档格式：{suffix or '无扩展名'}")
        if suffix == ".txt":
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError("TXT 文件必须使用 UTF-8 编码。") from error
            return ParsedDocument(
                blocks=blocks_from_text(document_id, text),
                parser_name="native-text",
                page_count=None,
            )

        # Docling accepts Paths. The temporary source is removed immediately
        # after conversion and never becomes part of data/uploads.
        with NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(content)
            source_path = Path(temporary.name)
        try:
            docling_document = self._convert(source_path)
            blocks = self._normalize(document_id, suffix, docling_document)
        finally:
            source_path.unlink(missing_ok=True)
        if not blocks:
            raise ValueError("文档解析完成，但没有得到可检索的文字或表格。")
        pages = [block.page_number for block in blocks if block.page_number]
        return ParsedDocument(
            blocks=blocks,
            parser_name="docling",
            page_count=max(pages, default=None),
        )

    def _convert(self, source_path: Path):
        if self._converter is not None:
            return self._converter.convert(source_path).document
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as error:
            raise RuntimeError(
                "尚未安装 Docling，请执行 pip install -r requirements.txt。"
            ) from error

        pdf_options = PdfPipelineOptions()
        # Docling only applies OCR where its PDF/image pipeline determines it is
        # needed, so ordinary text PDFs avoid a forced full-page OCR pass.
        pdf_options.do_ocr = True
        pdf_options.do_table_structure = True
        self._converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.PPTX,
                InputFormat.XLSX,
                InputFormat.IMAGE,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            },
        )
        return self._converter.convert(source_path).document

    @staticmethod
    def _normalize(document_id: UUID, suffix: str, doc) -> list[DocumentBlock]:
        blocks: list[DocumentBlock] = []
        heading_path: list[str] = []
        sheet_names = {
            str(group.self_ref): str(group.name)
            for group in getattr(doc, "groups", [])
            if str(getattr(getattr(group, "label", None), "value", "")) == "sheet"
        }
        for element, level in doc.iterate_items():
            label = str(getattr(getattr(element, "label", None), "value", "text"))
            content = DoclingDocumentParser._element_content(element, doc)
            if not content.strip():
                continue

            block_type = DoclingDocumentParser._block_type(label)
            if block_type in {DocumentBlockType.TITLE, DocumentBlockType.HEADING}:
                depth = max(1, int(level or 1))
                heading_path = heading_path[: depth - 1] + [content.strip()]

            provenance = element.prov[0] if getattr(element, "prov", None) else None
            page_number = getattr(provenance, "page_no", None)
            bbox = DoclingDocumentParser._bbox(provenance)
            slide_number = page_number if suffix == ".pptx" else None
            parent_ref = str(getattr(getattr(element, "parent", None), "cref", ""))
            sheet_name = sheet_names.get(parent_ref) if suffix == ".xlsx" else None
            cell_range = (
                DoclingDocumentParser._excel_range(provenance)
                if suffix == ".xlsx" and block_type == DocumentBlockType.TABLE
                else None
            )
            if suffix == ".xlsx":
                page_number = None
            index = len(blocks)
            blocks.append(
                DocumentBlock(
                    id=f"{document_id}:block:{index}",
                    document_id=document_id,
                    block_index=index,
                    block_type=block_type,
                    content=content.strip(),
                    heading_path=list(heading_path),
                    page_number=page_number,
                    bbox=bbox,
                    sheet_name=sheet_name,
                    cell_range=cell_range,
                    slide_number=slide_number,
                )
            )
        return blocks

    @staticmethod
    def _element_content(element, doc) -> str:
        label = str(getattr(getattr(element, "label", None), "value", ""))
        if label == "table" and hasattr(element, "export_to_markdown"):
            return element.export_to_markdown(doc=doc)
        return str(getattr(element, "text", "") or "")

    @staticmethod
    def _block_type(label: str) -> DocumentBlockType:
        mapping = {
            "title": DocumentBlockType.TITLE,
            "section_header": DocumentBlockType.HEADING,
            "list_item": DocumentBlockType.LIST_ITEM,
            "table": DocumentBlockType.TABLE,
            "code": DocumentBlockType.CODE,
            "picture": DocumentBlockType.PICTURE,
        }
        return mapping.get(label, DocumentBlockType.PARAGRAPH)

    @staticmethod
    def _bbox(provenance) -> BoundingBox | None:
        raw = getattr(provenance, "bbox", None)
        if raw is None:
            return None
        origin = str(getattr(getattr(raw, "coord_origin", None), "value", "TOPLEFT"))
        return BoundingBox(
            left=raw.l,
            top=raw.t,
            right=raw.r,
            bottom=raw.b,
            coordinate_origin="bottom_left" if origin == "BOTTOMLEFT" else "top_left",
        )

    @staticmethod
    def _excel_range(provenance) -> str | None:
        raw = getattr(provenance, "bbox", None)
        if raw is None:
            return None
        start_col = max(1, int(raw.l) + 1)
        start_row = max(1, int(raw.t) + 1)
        end_col = max(start_col, ceil(raw.r))
        end_row = max(start_row, ceil(raw.b))
        return (
            f"{DoclingDocumentParser._excel_column(start_col)}{start_row}:"
            f"{DoclingDocumentParser._excel_column(end_col)}{end_row}"
        )

    @staticmethod
    def _excel_column(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result
