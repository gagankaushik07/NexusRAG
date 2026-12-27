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


def extract_pdf(path: Path) -> list[ExtractedSection]:
    sections = []

    try:
        with pymupdf.open(path) as document:
            if document.needs_pass:
                raise DocumentParseError("Password-protected PDFs are not supported.")

            for page_index, page in enumerate(document):
                text = clean_text(page.get_text("text", sort=True))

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
