#!/usr/bin/env python3
import asyncio
import io
import logging
import os
import pathlib
import sys
import tarfile
import tempfile
from aiohttp import web


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT_DIR / "agents" / "automat_agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from utils.pdf_parser import convert_pdf_to_output_dir


logging.basicConfig(
    level=os.environ.get("PDF_PARSE_SERVICE_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("pdf_parse_service")


def _build_archive(output_dir: pathlib.Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(output_dir))
    buffer.seek(0)
    return buffer.read()


async def handle_parse(request: web.Request) -> web.Response:
    expected_token = request.app["auth_token"]
    if expected_token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header != f"Bearer {expected_token}":
            raise web.HTTPUnauthorized(text="missing or invalid bearer token")

    reader = await request.multipart()
    pdf_part = await reader.next()
    if pdf_part is None or pdf_part.name != "pdf":
        raise web.HTTPBadRequest(text="multipart field 'pdf' is required")

    filename = pathlib.Path(pdf_part.filename or "document.pdf").name

    async with request.app["semaphore"]:
        with tempfile.TemporaryDirectory(prefix="pdf_parse_service_") as tmp_dir:
            tmp_path = pathlib.Path(tmp_dir)
            pdf_path = tmp_path / filename
            output_dir = tmp_path / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            with pdf_path.open("wb") as fh:
                while True:
                    chunk = await pdf_part.read_chunk()
                    if not chunk:
                        break
                    fh.write(chunk)

            logger.info("Parsing %s", filename)
            summary = await asyncio.to_thread(convert_pdf_to_output_dir, pdf_path, output_dir)
            archive_bytes = _build_archive(output_dir)

    return web.Response(
        body=archive_bytes,
        content_type="application/gzip",
        headers={
            "X-Page-Count": str(summary["page_count"]),
            "X-Table-Count": str(summary["table_count"]),
            "X-Picture-Count": str(summary["picture_count"]),
            "X-Elapsed-Seconds": str(summary["elapsed_seconds"]),
        },
    )


async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


def create_app() -> web.Application:
    concurrency = int(os.environ.get("PDF_PARSE_SERVICE_CONCURRENCY", "1"))
    app = web.Application(client_max_size=1024 ** 3)
    app["semaphore"] = asyncio.Semaphore(concurrency)
    app["auth_token"] = os.environ.get("PDF_PARSE_SERVICE_TOKEN", "").strip()
    app.router.add_get("/health", handle_health)
    app.router.add_post("/parse", handle_parse)
    return app


def main() -> None:
    host = os.environ.get("PDF_PARSE_SERVICE_HOST", "0.0.0.0")
    port = int(os.environ.get("PDF_PARSE_SERVICE_PORT", "8765"))
    logger.info("Starting PDF parse service on %s:%s", host, port)
    web.run_app(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
