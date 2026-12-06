import asyncio
import json
import logging
import os
import re
import sys
from io import BytesIO
from pathlib import Path

MAX_PDF_BYTES = 20_000_000
MAX_PDF_PAGES = 100
WORKER_PATH = str(Path(__file__).resolve())
VISUAL_REQUEST = re.compile(r"скан|диаграмм|график|схем|таблиц|chart|diagram|scan|table", re.I)


async def extract_pdf(
    data: bytes, filename: str, question: str, *, time_limit: float
) -> str | None:
    from pakko.documents import DocumentError, Fragment, select_fragments

    if not 0 < len(data) <= MAX_PDF_BYTES:
        raise DocumentError("PDF exceeds size limit")
    environment = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        WORKER_PATH,
        "text" if len(data) > 400_000 and not VISUAL_REQUEST.search(question) else "validate",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=environment,
    )
    try:
        async with asyncio.timeout(time_limit):
            output, _ = await process.communicate(data)
    except TimeoutError as exc:
        raise DocumentError("PDF extraction reached its time limit") from exc
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
    if process.returncode:
        raise DocumentError("PDF is corrupted, encrypted or outside extraction limits")
    return (
        select_fragments(filename, [Fragment(*item) for item in json.loads(output)], question)
        if output and output != b"[]"
        else None
    )


def _read_pdf() -> None:
    if sys.platform != "win32":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (400_000_000, 400_000_000))
        resource.setrlimit(resource.RLIMIT_CPU, (4, 4))

    from pypdf import PdfReader

    logging.disable(logging.CRITICAL)
    data = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    if not 0 < len(data) <= MAX_PDF_BYTES:
        raise ValueError("Invalid PDF size")
    document = PdfReader(BytesIO(data), strict=True)
    if document.is_encrypted or not 1 <= len(document.pages) <= MAX_PDF_PAGES:
        raise ValueError("Invalid PDF page count or encryption")
    fragments = []
    if sys.argv[1:] == ["text"]:
        for page_number, page in enumerate(document.pages, 1):
            content = page.get_contents()
            if content and len(content.get_data()) > 1_000_000:
                raise ValueError("PDF page exceeds content size limit")
            text = page.extract_text().strip()
            if text:
                fragments.append((f"PDF physical page {page_number}", text[:1400]))
    sys.stdout.buffer.write(json.dumps(fragments, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    _read_pdf()
