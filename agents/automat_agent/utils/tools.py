import logging
import os
import pathlib
import tarfile
from typing import Any
from urllib.parse import urljoin
import io

import aiohttp
from claude_agent_sdk import tool

from utils.pdf_parser import convert_pdf_to_output_dir

logger = logging.getLogger("automat.tools")

# Define a custom tool using the @tool decorator
# @tool("get_weather", "Get current temperature for a location using coordinates", {"latitude": float, "longitude": float})
# async def get_weather(args: dict[str, Any]) -> dict[str, Any]:
#     # Call weather API
#     async with aiohttp.ClientSession() as session:
#         async with session.get(
#             f"https://api.open-meteo.com/v1/forecast?latitude={args['latitude']}&longitude={args['longitude']}&current=temperature_2m&temperature_unit=fahrenheit"
#         ) as response:
#             data = await response.json()

#     return {
#         "content": [{
#             "type": "text",
#             "text": f"Temperature: {data['current']['temperature_2m']}°F"
#         }]
#     }


@tool("ParsePDF", "Parse a PDF file and return the directory of the converted files", {"pdf_full_path": str, "output_full_dir": str})
async def parse_pdf(args: dict[str, Any]) -> dict[str, Any]:
    pdf_path = pathlib.Path(args['pdf_full_path'])
    output_dir = pathlib.Path(args['output_full_dir'])
    try:
        if not pdf_path.exists() or not pdf_path.is_file() or not pdf_path.as_posix().lower().endswith('.pdf'):
            return {
                "content": [{
                    "type": "text",
                    "text": "Input PDF file not found or is not a PDF file"
                }]
            }

        output_dir.mkdir(parents=True, exist_ok=True)

        service_url = os.environ.get("AUTOMAT_PDF_PARSE_SERVICE_URL", "").strip()
        if service_url:
            result = await _parse_pdf_via_service(pdf_path, output_dir, service_url)
            result_summary = (
                f"remote service parsed {pdf_path} into {output_dir} "
                f"({result.get('page_count', 0)} pages, "
                f"{result.get('table_count', 0)} tables, "
                f"{result.get('picture_count', 0)} pictures)"
            )
        else:
            result = convert_pdf_to_output_dir(pdf_path, output_dir)
            result_summary = (
                f"local parser converted {pdf_path} into {output_dir} "
                f"({result['page_count']} pages, {result['table_count']} tables, "
                f"{result['picture_count']} pictures in {result['elapsed_seconds']}s)"
            )
        logger.debug(result_summary)

    except Exception as e:
        logger.error(f"Error parsing PDF file {pdf_path}: {e}")
        return {
            "content": [{
                "type": "text",
                "text": f"Error parsing PDF file {pdf_path}: {e}"
            }],
            "is_error": True
        }
    return {
        "content": [{
            "type": "text",
            "text": f"PDF file {pdf_path} parsed successfully and saved to {output_dir}. You should read the markdown files and images to understand the content of the PDF file."
        }],
    }


def _safe_extract_tarball(tar_bytes: bytes, output_dir: pathlib.Path) -> None:
    output_dir_resolved = output_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as archive:
        for member in archive.getmembers():
            member_path = output_dir_resolved / member.name
            if not str(member_path.resolve()).startswith(str(output_dir_resolved)):
                raise ValueError(f"Refusing to extract unsafe archive member: {member.name}")
        archive.extractall(output_dir_resolved)


async def _parse_pdf_via_service(
    pdf_path: pathlib.Path,
    output_dir: pathlib.Path,
    service_url: str,
) -> dict[str, Any]:
    timeout_seconds = float(os.environ.get("AUTOMAT_PDF_PARSE_SERVICE_TIMEOUT_SECONDS", "1800"))
    endpoint = urljoin(service_url.rstrip("/") + "/", "parse")
    headers = {}
    auth_token = os.environ.get("AUTOMAT_PDF_PARSE_SERVICE_TOKEN", "").strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    data = aiohttp.FormData()
    with pdf_path.open("rb") as fh:
        data.add_field(
            "pdf",
            fh,
            filename=pdf_path.name,
            content_type="application/pdf",
        )

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout_seconds)
        ) as session:
            async with session.post(endpoint, data=data, headers=headers) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise RuntimeError(
                        f"PDF parse service error {response.status}: {error_text}"
                    )

                tar_bytes = await response.read()
                summary = {
                    "page_count": int(response.headers.get("X-Page-Count", "0")),
                    "table_count": int(response.headers.get("X-Table-Count", "0")),
                    "picture_count": int(response.headers.get("X-Picture-Count", "0")),
                    "elapsed_seconds": float(response.headers.get("X-Elapsed-Seconds", "0")),
                }

    _safe_extract_tarball(tar_bytes, output_dir)
    return summary
