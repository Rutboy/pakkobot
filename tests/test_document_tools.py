from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from pypdf import PdfWriter

from pakko.documents import DOCX_MIME, XLSX_MIME, DocumentError, DocumentSnapshot, extract_document
from pakko.files import validated_artifact
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.pdf_text import extract_pdf


def archive(parts: dict[str, str]) -> bytes:
    file = BytesIO()
    with ZipFile(file, "w", ZIP_DEFLATED) as zipped:
        for name, value in parts.items():
            zipped.writestr(name, value)
    return file.getvalue()


def test_docx_chunks_keep_structural_locations() -> None:
    document = archive(
        {
            "[Content_Types].xml": f'<Types><Override ContentType="{DOCX_MIME}.main+xml"/></Types>',
            "word/document.xml": (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Start</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>Contract deadline is February 2.</w:t></w:r></w:p>"
                "</w:body></w:document>"
            ),
        }
    )
    fragments = extract_document("contract.docx", DOCX_MIME, document, "contract deadline")
    assert "[paragraph 2]" in fragments
    assert "Contract deadline is February 2." in fragments


def test_xlsx_exposes_formula_without_inventing_a_cached_value() -> None:
    workbook = archive(
        {
            "[Content_Types].xml": f'<Types><Override ContentType="{XLSX_MIME}.main+xml"/></Types>',
            "xl/workbook.xml": (
                '<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Sales" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                "</Relationships>"
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet><sheetData><row r="2"><c r="B2"><f>SUM(A1:A5)</f></c>'
                "</row></sheetData></worksheet>"
            ),
        }
    )
    fragments = extract_document("sales.xlsx", XLSX_MIME, workbook, "Sales")
    assert "[Sales!B2]" in fragments
    assert "SUM(A1:A5)" in fragments and "no cached value" in fragments


@pytest.mark.parametrize("part", ["word/vbaProject.bin", "../outside.xml"])
def test_office_archive_rejects_non_document_parts(part: str) -> None:
    with pytest.raises(DocumentError):
        extract_document("bad.docx", DOCX_MIME, archive({part: "bad"}), "read")


def test_artifact_csv_defuses_formulas_and_requires_safe_extension() -> None:
    item = validated_artifact("../sales.csv", b'name,value\r\n"=1+1",-12\r\n')
    assert item.filename == "sales.csv"
    assert b"'=1+1,-12" in item.data
    with pytest.raises(ValueError):
        validated_artifact("file.exe", b"no")


@pytest.mark.asyncio
async def test_pdf_rejects_malformed_input_before_visual_analysis() -> None:
    with pytest.raises(DocumentError):
        await extract_pdf(b"%PDF-1.7\ntruncated\n%%EOF", "test.pdf", "page 1", time_limit=5)


def test_csv_summary_counts_missing_and_preserves_decimal_precision() -> None:
    report = extract_document("sales.csv", "text/csv", b"name;sales\na;0,1\nb;0,2\nc;\n", "sales")
    assert "3 non-empty records" in report
    assert "count=2, empty=1, sum=0.3" in report


@pytest.mark.asyncio
async def test_pdf_worker_accepts_real_pdf_in_visual_path() -> None:
    pdf = PdfWriter()
    pdf.add_blank_page(20, 20)
    with BytesIO() as data:
        pdf.write(data)
        assert await extract_pdf(data.getvalue(), "valid.pdf", "table", time_limit=5) is None


@pytest.mark.asyncio
async def test_document_reuse_is_owner_and_generation_bound(tmp_path) -> None:
    repository = SQLiteMemoryRepository(tmp_path / "documents.sqlite3")
    await repository.init()
    context = await repository.get_context(123, 1)
    document = DocumentSnapshot(17, "report.csv", "text/csv", b"name,value\na,1", 60)
    assert await repository.append_exchange(
        123, "Analyze report", "A = 1", context.generation, document=document
    )
    assert await repository.latest_document(123, 99, context.generation) is None
    assert await repository.latest_document(123, 17, "stale-generation") is None
    assert (await repository.latest_document(123, 17, context.generation)).data == document.data
    await repository.clear_chat(123)
    assert await repository.latest_document(123, 17, context.generation) is None
