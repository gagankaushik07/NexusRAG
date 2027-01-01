from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as WordDocument

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".csv",
    ".log",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
    ".html",
    ".css",
    ".scss",
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".sql",
    ".sh",
    ".ipynb",
}


@dataclass
class ExtractedSection:
    section_index: int
    page_number: int | None
    text: str


class DocumentParseError(Exception):
    """Raised when a document cannot be safely parsed."""


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return "".join(
        char for char in text if char in "\n\t" or char.isprintable()
    ).strip()


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract PDF text in natural reading order for common two-column pages."""
    blocks = [
        block
        for block in page.get_text("blocks")
        if len(block) >= 5 and block[4].strip()
    ]

    if not blocks:
        return ""

    page_width = page.rect.width
    page_height = page.rect.height
    midpoint = page_width / 2

    content_blocks = []

    for block in blocks:
        x0, y0, x1, y1, block_text = block[:5]

        # Ignore small isolated page numbers near the page edges.
        is_edge_number = (
            y0 < 45 or y1 > page_height - 45
        ) and len(block_text.strip()) <= 4

        if is_edge_number:
            continue

        content_blocks.append(block)

    left_blocks = []
    right_blocks = []
    spanning_blocks = []

    for block in content_blocks:
        x0, _, x1, _, _ = block[:5]
        block_center = (x0 + x1) / 2

        if x0 < midpoint < x1:
            spanning_blocks.append(block)
        elif block_center < midpoint:
            left_blocks.append(block)
        else:
            right_blocks.append(block)

    # Preserve natural top-to-bottom order for single-column pages,
    # using the filtered blocks so page numbers are not reintroduced.
    if not left_blocks or not right_blocks:
        ordered_blocks = sorted(content_blocks, key=lambda block: (block[1], block[0]))
        return clean_text("\n".join(block[4] for block in ordered_blocks))

    def block_position(block):
        return block[1], block[0]

    left_blocks.sort(key=block_position)
    right_blocks.sort(key=block_position)
    spanning_blocks.sort(key=block_position)

    # If full-width content exists, retain its vertical position.
    if spanning_blocks:
        ordered_blocks = []
        column_blocks = left_blocks + right_blocks

        for spanning in spanning_blocks:
            spanning_y = spanning[1]

            preceding = [
                block for block in column_blocks
                if block[3] <= spanning_y
            ]

            for block in sorted(preceding, key=block_position):
                if block not in ordered_blocks:
                    ordered_blocks.append(block)

            if spanning not in ordered_blocks:
                ordered_blocks.append(spanning)

        remaining_left = [
            block for block in left_blocks
            if block not in ordered_blocks
        ]
        remaining_right = [
            block for block in right_blocks
            if block not in ordered_blocks
        ]

        ordered_blocks.extend(sorted(remaining_left, key=block_position))
        ordered_blocks.extend(sorted(remaining_right, key=block_position))
    else:
        # Standard two-column reading order: complete left, then right.
        ordered_blocks = left_blocks + right_blocks

    return clean_text("\n".join(block[4] for block in ordered_blocks))

def extract_pdf(path: Path) -> list[ExtractedSection]:
    sections = []

    try:
        with pymupdf.open(path) as document:
            if document.needs_pass:
                raise DocumentParseError("Password-protected PDFs are not supported.")

            for page_index, page in enumerate(document):
                text = _extract_page_text(page)

                sections.append(
                    ExtractedSection(
                        section_index=page_index + 1,
                        page_number=page_index + 1,
                        text=text,
                    )
                )

    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError("Could not parse this PDF document.") from exc

    if not any(section.text for section in sections):
        raise DocumentParseError(
            "No extractable text found. This may be a scanned PDF; OCR "
            "support is not included in this version."
        )

    return sections


def extract_docx(path: Path) -> list[ExtractedSection]:
    try:
        document = WordDocument(path)

        parts = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]

                if any(cells):
                    parts.append(" | ".join(cells))

        text = clean_text("\n".join(parts))

    except Exception as exc:
        raise DocumentParseError("Could not parse this DOCX document.") from exc

    if not text:
        raise DocumentParseError("No extractable text found in this DOCX document.")

    return [
        ExtractedSection(
            section_index=1,
            page_number=None,
            text=text,
        )
    ]


def extract_text_file(path: Path) -> list[ExtractedSection]:
    try:
        raw = path.read_bytes()

        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")

        text = clean_text(text)

    except Exception as exc:
        raise DocumentParseError(
            "Could not decode this text or source-code file."
        ) from exc

    if not text:
        raise DocumentParseError("The uploaded file contains no extractable text.")

    return [
        ExtractedSection(
            section_index=1,
            page_number=None,
            text=text,
        )
    ]


def parse_document(path: Path) -> list[ExtractedSection]:
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(f"Unsupported document extension: {extension}")

    if extension == ".pdf":
        return extract_pdf(path)

    if extension == ".docx":
        return extract_docx(path)

    return extract_text_file(path)
