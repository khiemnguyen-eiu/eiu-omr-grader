from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable


def create_run_dir(root: Path | str = "grader_runs") -> Path:
    base = Path(root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / stamp
    index = 1
    while run_dir.exists():
        run_dir = base / f"{stamp}_{index}"
        index += 1
    for child in ("input", "images", "output", "solutions", "reports"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    return run_dir


def save_uploaded_file(uploaded_file: object, destination_dir: Path) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    name = getattr(uploaded_file, "name", "uploaded_file")
    path = destination_dir / Path(name).name
    with path.open("wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return path


def copy_input_file(source: Path, destination_dir: Path) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    target = destination_dir / source.name
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return target


def convert_pdf_to_images(
    pdf_path: Path,
    image_dir: Path,
    dpi: int = 220,
    progress_callback: Callable[[int, int, Path], None] | None = None,
) -> list[Path]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF conversion. Install requirements-grader.txt.") from exc

    image_dir.mkdir(parents=True, exist_ok=True)
    document = fitz.open(pdf_path)
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    paths: list[Path] = []
    try:
        for index, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = image_dir / f"page_{index:03d}.png"
            pixmap.save(out_path)
            paths.append(out_path)
            if progress_callback:
                progress_callback(index, len(document), out_path)
    finally:
        document.close()
    return paths


def collect_images(path: Path) -> list[Path]:
    image_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    if path.is_file() and path.suffix.lower() in image_extensions:
        return [path]
    if not path.is_dir():
        return []
    return sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() in image_extensions)

