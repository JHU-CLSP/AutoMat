import pathlib
import time
from functools import lru_cache

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRefMode, PictureItem, TableItem


@lru_cache(maxsize=1)
def get_document_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    # scale=1 is roughly 72 DPI; scale=2 gives higher-quality page images.
    pipeline_options.images_scale = 2
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def convert_pdf_to_output_dir(
    pdf_path: pathlib.Path,
    output_dir: pathlib.Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    converter = get_document_converter()
    conv_res = converter.convert(pdf_path)
    doc_filename = conv_res.input.file.stem

    page_count = 0
    for page_no, page in conv_res.document.pages.items():
        page_no = page.page_no
        page_image_filename = output_dir / f"{doc_filename}-{page_no}.png"
        with page_image_filename.open("wb") as fp:
            page.image.pil_image.save(fp, format="PNG")
        page_count += 1

    table_count = 0
    picture_count = 0
    for element, _level in conv_res.document.iterate_items():
        if isinstance(element, TableItem):
            table_count += 1
            element_image_filename = output_dir / f"{doc_filename}-table-{table_count}.png"
            with element_image_filename.open("wb") as fp:
                element.get_image(conv_res.document).save(fp, "PNG")

        if isinstance(element, PictureItem):
            picture_count += 1
            element_image_filename = output_dir / f"{doc_filename}-picture-{picture_count}.png"
            with element_image_filename.open("wb") as fp:
                element.get_image(conv_res.document).save(fp, "PNG")

    md_filename = output_dir / f"{doc_filename}-with-image-refs.md"
    conv_res.document.save_as_markdown(
        md_filename,
        image_mode=ImageRefMode.REFERENCED,
    )

    return {
        "markdown_path": str(md_filename),
        "page_count": page_count,
        "table_count": table_count,
        "picture_count": picture_count,
        "elapsed_seconds": round(time.time() - start_time, 3),
    }
