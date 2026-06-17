#!/usr/bin/env python3
"""Organize photos/videos/documents and gather exact duplicate photos."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Sequence


PHOTO_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".bmp",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".3gp",
    ".wmv",
}

PDF_EXTENSIONS = {".pdf"}

DOCUMENT_EXTENSIONS = {
    ".csv",
    ".doc",
    ".docx",
    ".md",
    ".odt",
    ".pages",
    ".ppt",
    ".pptx",
    ".rtf",
    ".txt",
    ".xls",
    ".xlsx",
}

SORT_OUTPUT_DIRS = {"photos", "videos", "others", "duplicates", "faces"}
OTHER_OUTPUT_DIRS = {"pdf", "docs", "temp"}
FACE_OUTPUT_DIRS = {"people", "others", "errors"}
HASH_CHUNK_SIZE = 1024 * 1024
FACE_MODEL_NAME = "Facenet512"
FACE_DETECTOR_BACKEND = "retinaface"
FACE_CLUSTER_EPS = 0.32
FACE_INDEX_NAME = ".face_index.json"
HUMAN_INDEX_NAME = ".human_index.json"
HUMAN_DETECTOR_BACKEND = "opencv"
OPENCV_MAX_IMAGE_DIMENSION = 1200
DASHBOARD_SETUP_MESSAGE = (
    "Dashboard dependencies are missing. Run: pip install -r requirements-dashboard.txt "
    "or use --no-dashboard."
)
DEFAULT_FACE_BATCH_SIZE = 4
_FAST_DETECTOR_LOCAL = threading.local()


@dataclass
class SortSummary:
    photos_moved: int = 0
    videos_moved: int = 0
    others_moved: int = 0
    pdfs_moved: int = 0
    docs_moved: int = 0
    temp_moved: int = 0
    renamed_files: int = 0


@dataclass
class DedupeSummary:
    duplicate_photos_moved: int = 0
    renamed_files: int = 0


@dataclass
class OtherSummary:
    pdfs_moved: int = 0
    docs_moved: int = 0
    temp_moved: int = 0
    renamed_files: int = 0


@dataclass
class FaceRecord:
    photo: Path
    file_hash: str
    embeddings: list[list[float]]
    person_ids: list[str]
    status: str
    error_message: str = ""


@dataclass
class HumanRecord:
    photo: Path
    file_hash: str
    status: str
    detector: str = HUMAN_DETECTOR_BACKEND
    error_message: str = ""


@dataclass
class FaceSummary:
    photos_analyzed: int = 0
    human_photos: int = 0
    no_human_photos: int = 0
    faces_detected: int = 0
    person_groups: int = 0
    links_created: int = 0
    renamed_links: int = 0
    error_photos: int = 0


@dataclass
class FaceAnalysisResult:
    photo: Path
    file_hash: str
    embeddings: list[list[float]]
    status: str
    error_message: str = ""


@dataclass
class FacePhotoTask:
    photo: Path
    file_hash: str


@dataclass
class PreparedFacePhoto:
    photo: Path
    file_hash: str
    image_path: Path | None
    error_message: str = ""


class ProgressTracker:
    def __init__(
        self,
        total: int,
        label: str,
        dashboard_enabled: bool | None = None,
    ) -> None:
        self.total = total
        self.label = label
        self.done = 0
        self.current = "Starting"
        self.started_at = time.monotonic()
        self.dashboard_enabled = should_enable_dashboard(dashboard_enabled)
        self.live = None
        self.details: dict[str, str] = {}

        if not self.dashboard_enabled:
            return

        try:
            from rich.live import Live

            load_dashboard_dependencies()
        except ImportError as error:
            raise ImportError(DASHBOARD_SETUP_MESSAGE) from error

        self.live = Live(
            self.render(),
            refresh_per_second=2,
            transient=False,
        )
        self.live.start()

    def step(self, current: str | Path) -> None:
        self.done += 1
        self.current = Path(current).name if isinstance(current, Path) else str(current)
        self.refresh()

    def refresh(self) -> None:
        if self.live is not None:
            self.live.update(self.render())

    def update_details(self, **details: object) -> None:
        self.details = {key: str(value) for key, value in details.items()}
        self.refresh()

    def finish(self) -> None:
        self.current = "Complete"
        self.refresh()
        if self.live is not None:
            self.live.stop()
            self.live = None

    def render(self):
        from rich import box
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table

        elapsed = max(time.monotonic() - self.started_at, 0.001)
        rate = self.done / elapsed if self.done else 0.0
        remaining = max(self.total - self.done, 0)
        eta = remaining / rate if rate else None
        percent = (self.done / self.total * 100) if self.total else 100.0
        cpu, memory, gpu = system_usage_snapshot()

        table = Table.grid(expand=True)
        table.add_column(ratio=1)
        table.add_column(justify="right")
        table.add_row("Command", self.label)
        table.add_row("Current", truncate_middle(self.current, 80))
        table.add_row("Progress", f"{self.done}/{self.total} done, {remaining} remain")
        table.add_row("Percent", f"{percent:.1f}%")
        table.add_row("Elapsed", format_duration(elapsed))
        table.add_row("ETA", format_duration(eta) if eta is not None else "calculating")
        table.add_row("Speed", f"{rate:.2f} files/sec")
        table.add_row("CPU", f"{cpu:.1f}%")
        table.add_row(
            "RAM",
            f"{format_bytes(memory.used)} / {format_bytes(memory.total)} ({memory.percent:.1f}%)",
        )
        table.add_row("GPU", gpu)
        for key, value in self.details.items():
            table.add_row(key, value)

        layout = Table.grid(expand=True)
        layout.add_row(ProgressBar(total=max(self.total, 1), completed=min(self.done, self.total)))
        layout.add_row(table)

        return Panel(layout, title="Media Organizer Dashboard", box=box.ROUNDED)


def should_enable_dashboard(dashboard_enabled: bool | None) -> bool:
    if dashboard_enabled is not None:
        return dashboard_enabled
    return sys.stdout.isatty()


def load_dashboard_dependencies():
    try:
        import psutil

        return psutil
    except ImportError as error:
        raise ImportError(DASHBOARD_SETUP_MESSAGE) from error


def system_usage_snapshot():
    psutil = load_dashboard_dependencies()
    cpu = psutil.cpu_percent(interval=None)
    memory = psutil.virtual_memory()
    gpu = gpu_usage_snapshot()
    return cpu, memory, gpu


def gpu_usage_snapshot() -> str:
    try:
        import GPUtil

        gpus = GPUtil.getGPUs()
    except Exception:
        return "unavailable"

    if not gpus:
        return "unavailable"

    gpu = gpus[0]
    return f"{gpu.name}: {gpu.load * 100:.1f}%"


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_bytes(value: int | float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def truncate_middle(value: str, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    keep = max_length - 3
    left = keep // 2
    right = keep - left
    return f"{value[:left]}...{value[-right:]}"


def resolve_folder(folder: str | Path) -> Path:
    path = Path(folder).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Folder does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Path is not a folder: {path}")
    return path


def is_photo(path: Path) -> bool:
    return path.suffix.lower() in PHOTO_EXTENSIONS


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_pdf(path: Path) -> bool:
    return path.suffix.lower() in PDF_EXTENSIONS


def is_document(path: Path) -> bool:
    return path.suffix.lower() in DOCUMENT_EXTENSIONS


def is_inside(path: Path, possible_parent: Path) -> bool:
    try:
        path.relative_to(possible_parent)
    except ValueError:
        return False
    return True


def unique_destination(destination: Path) -> tuple[Path, bool]:
    if not destination.exists():
        return destination, False

    parent = destination.parent
    stem = destination.stem
    suffix = destination.suffix
    counter = 1

    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate, True
        counter += 1


def iter_files_recursive(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*") if path.is_file())


def should_skip_sort_file(path: Path, root: Path) -> bool:
    return any(is_inside(path, root / dirname) for dirname in SORT_OUTPUT_DIRS)


def should_skip_other_file(path: Path, others_dir: Path) -> bool:
    return any(is_inside(path, others_dir / dirname) for dirname in OTHER_OUTPUT_DIRS)


def should_skip_face_file(path: Path, photos_dir: Path) -> bool:
    return any(is_inside(path, photos_dir / dirname) for dirname in FACE_OUTPUT_DIRS)


def move_file_to(source: Path, destination_dir: Path) -> tuple[Path, bool]:
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination, renamed = unique_destination(destination_dir / source.name)
    if source == destination:
        return destination, False
    shutil.move(str(source), str(destination))
    return destination, renamed


def move_file(source: Path, destination_dir: Path) -> bool:
    _, renamed = move_file_to(source, destination_dir)
    return renamed


def link_file(source: Path, destination_dir: Path) -> tuple[bool, bool]:
    destination_dir.mkdir(parents=True, exist_ok=True)

    existing_destination = destination_dir / source.name
    if existing_destination.exists() and existing_destination.samefile(source):
        return False, False

    destination, renamed = unique_destination(existing_destination)

    try:
        os.link(source, destination)
    except OSError as error:
        raise OSError(
            "Could not create hard link. The source and destination may be on "
            "different filesystems, or this filesystem may not support hard links. "
            f"Source: {source}. Destination: {destination}."
        ) from error

    return True, renamed


def sort_media(folder: str | Path, dashboard_enabled: bool | None = None) -> SortSummary:
    root = resolve_folder(folder)
    photos_dir = root / "photos"
    videos_dir = root / "videos"
    others_dir = root / "others"
    summary = SortSummary()

    photos_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)
    others_dir.mkdir(exist_ok=True)

    sources = [
        source for source in iter_files_recursive(root) if not should_skip_sort_file(source, root)
    ]
    tracker = ProgressTracker(len(sources), "sort", dashboard_enabled)

    try:
        for source in sources:
            if is_photo(source):
                renamed = move_file(source, photos_dir)
                summary.photos_moved += 1
            elif is_video(source):
                renamed = move_file(source, videos_dir)
                summary.videos_moved += 1
            else:
                renamed = move_file(source, others_dir)
                summary.others_moved += 1

            if renamed:
                summary.renamed_files += 1
            tracker.step(source)
    finally:
        tracker.finish()

    other_summary = sort_others(root, dashboard_enabled)
    summary.pdfs_moved += other_summary.pdfs_moved
    summary.docs_moved += other_summary.docs_moved
    summary.temp_moved += other_summary.temp_moved
    summary.renamed_files += other_summary.renamed_files

    return summary


def sort_others(folder: str | Path, dashboard_enabled: bool | None = None) -> OtherSummary:
    root = resolve_folder(folder)
    others_dir = root / "others"
    pdf_dir = others_dir / "pdf"
    docs_dir = others_dir / "docs"
    temp_dir = others_dir / "temp"
    summary = OtherSummary()

    if not others_dir.exists():
        raise FileNotFoundError(f"Others folder does not exist: {others_dir}")
    if not others_dir.is_dir():
        raise NotADirectoryError(f"Others path is not a folder: {others_dir}")

    pdf_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)
    temp_dir.mkdir(exist_ok=True)

    sources = [
        source
        for source in iter_files_recursive(others_dir)
        if not should_skip_other_file(source, others_dir)
    ]
    tracker = ProgressTracker(len(sources), "sort-others", dashboard_enabled)

    try:
        for source in sources:
            if is_pdf(source):
                renamed = move_file(source, pdf_dir)
                summary.pdfs_moved += 1
            elif is_document(source):
                renamed = move_file(source, docs_dir)
                summary.docs_moved += 1
            else:
                renamed = move_file(source, temp_dir)
                summary.temp_moved += 1

            if renamed:
                summary.renamed_files += 1
            tracker.step(source)
    finally:
        tracker.finish()

    return summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dedupe_photos(folder: str | Path, dashboard_enabled: bool | None = None) -> DedupeSummary:
    root = resolve_folder(folder)
    photos_dir = root / "photos"
    duplicates_dir = root / "duplicates"
    summary = DedupeSummary()

    if not photos_dir.exists():
        raise FileNotFoundError(f"Photos folder does not exist: {photos_dir}")
    if not photos_dir.is_dir():
        raise NotADirectoryError(f"Photos path is not a folder: {photos_dir}")

    photos = [photo for photo in iter_files_recursive(photos_dir) if is_photo(photo)]
    tracker = ProgressTracker(len(photos), "dedupe", dashboard_enabled)
    files_by_hash: dict[str, list[Path]] = {}

    try:
        for photo in photos:
            files_by_hash.setdefault(sha256_file(photo), []).append(photo)
            tracker.step(photo)
    finally:
        tracker.finish()

    duplicates_dir.mkdir(exist_ok=True)

    for matching_files in files_by_hash.values():
        if len(matching_files) < 2:
            continue

        for duplicate in matching_files[1:]:
            renamed = move_file(duplicate, duplicates_dir)
            summary.duplicate_photos_moved += 1
            if renamed:
                summary.renamed_files += 1

    return summary


def load_deepface_dependency():
    try:
        from deepface import DeepFace
    except (ImportError, ValueError) as error:
        raise ImportError(
            "Face analysis dependencies are missing or incomplete. Create/use a "
            "Python 3.11/3.12 virtual environment and run: "
            "pip install -r requirements-face.txt"
        ) from error

    return DeepFace


def load_dbscan_dependency():
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as error:
        raise ImportError(
            "Face grouping dependency is missing. Create/use a Python 3.11/3.12 "
            "virtual environment and run: pip install -r requirements-face.txt"
        ) from error

    return DBSCAN


def load_opencv_dependency():
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "Fast human detection requires OpenCV. Run: pip install -r requirements-face.txt"
        ) from error

    return cv2


def load_opencv_face_detector():
    cv2 = load_opencv_dependency()
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise ImportError(f"Could not load OpenCV face detector: {cascade_path}")

    return cv2, detector


def thread_opencv_face_detector():
    detector_state = getattr(_FAST_DETECTOR_LOCAL, "detector_state", None)
    if detector_state is None:
        detector_state = load_opencv_face_detector()
        _FAST_DETECTOR_LOCAL.detector_state = detector_state

    return detector_state


def prepare_face_image(photo: Path, cache_dir: Path, file_hash: str | None = None) -> Path:
    if photo.suffix.lower() not in {".heic", ".heif"}:
        return photo

    try:
        from PIL import Image
        import pillow_heif
    except ImportError as error:
        raise ImportError(
            "HEIC/HEIF photos require pillow and pillow-heif. Run: "
            "pip install -r requirements-face.txt"
        ) from error

    pillow_heif.register_heif_opener()
    cache_dir.mkdir(parents=True, exist_ok=True)
    converted = cache_dir / f"{photo.stem}_{(file_hash or sha256_file(photo))[:12]}.jpg"
    if converted.exists():
        return converted

    with Image.open(photo) as image:
        image.convert("RGB").save(converted, "JPEG")

    return converted


def prepare_face_photo(task: FacePhotoTask, cache_dir: Path) -> PreparedFacePhoto:
    try:
        return PreparedFacePhoto(
            photo=task.photo,
            file_hash=task.file_hash,
            image_path=prepare_face_image(task.photo, cache_dir, task.file_hash),
        )
    except Exception as error:
        return PreparedFacePhoto(
            photo=task.photo,
            file_hash=task.file_hash,
            image_path=None,
            error_message=str(error),
        )


def iter_prepared_face_photos(
    tasks: list[FacePhotoTask],
    cache_dir: Path,
    workers: int,
    max_pending: int,
):
    if workers == 1:
        for task in tasks:
            yield prepare_face_photo(task, cache_dir)
        return

    task_iterator = iter(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        pending: dict[concurrent.futures.Future[PreparedFacePhoto], FacePhotoTask] = {}

        def submit_next() -> None:
            try:
                task = next(task_iterator)
            except StopIteration:
                return
            pending[executor.submit(prepare_face_photo, task, cache_dir)] = task

        for _ in range(max_pending):
            submit_next()

        while pending:
            done, _ = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                task = pending.pop(future)
                try:
                    yield future.result()
                except Exception as error:
                    yield PreparedFacePhoto(
                        photo=task.photo,
                        file_hash=task.file_hash,
                        image_path=None,
                        error_message=str(error),
                    )
                submit_next()


def resize_for_opencv_detection(image, cv2):
    height, width = image.shape[:2]
    largest_dimension = max(height, width)
    if largest_dimension <= OPENCV_MAX_IMAGE_DIMENSION:
        return image

    scale = OPENCV_MAX_IMAGE_DIMENSION / largest_dimension
    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def opencv_face_count(image_path: Path, cv2, detector) -> int:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")

    image = resize_for_opencv_detection(image, cv2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return len(faces)


def analyze_human_photo_task(task: FacePhotoTask, cache_dir: Path) -> HumanRecord:
    try:
        image_path = prepare_face_image(task.photo, cache_dir, task.file_hash)
        cv2, detector = thread_opencv_face_detector()
        face_count = opencv_face_count(image_path, cv2, detector)
        return HumanRecord(
            photo=task.photo,
            file_hash=task.file_hash,
            status="human" if face_count else "no_human",
        )
    except Exception as error:
        return HumanRecord(
            photo=task.photo,
            file_hash=task.file_hash,
            status="error",
            error_message=str(error),
        )


def iter_human_analysis_results(
    tasks: list[FacePhotoTask],
    cache_dir: Path,
    workers: int,
    max_pending: int,
):
    if workers == 1:
        for task in tasks:
            yield analyze_human_photo_task(task, cache_dir)
        return

    task_iterator = iter(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        pending: dict[concurrent.futures.Future[HumanRecord], FacePhotoTask] = {}

        def submit_next() -> None:
            try:
                task = next(task_iterator)
            except StopIteration:
                return
            pending[executor.submit(analyze_human_photo_task, task, cache_dir)] = task

        for _ in range(max_pending):
            submit_next()

        while pending:
            done, _ = concurrent.futures.wait(
                pending,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                task = pending.pop(future)
                try:
                    yield future.result()
                except Exception as error:
                    yield HumanRecord(
                        photo=task.photo,
                        file_hash=task.file_hash,
                        status="error",
                        error_message=str(error),
                    )
                submit_next()


def face_embeddings_for_photo(photo: Path, cache_dir: Path, deepface) -> list[list[float]]:
    image_path = prepare_face_image(photo, cache_dir)

    try:
        representations = deepface.represent(
            img_path=str(image_path),
            model_name=FACE_MODEL_NAME,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except ValueError:
        return []

    embeddings: list[list[float]] = []
    for representation in representations:
        embedding = representation.get("embedding")
        if embedding:
            embeddings.append([float(value) for value in embedding])

    return embeddings


def is_no_face_error(error: Exception) -> bool:
    message = str(error).lower()
    return "face could not be detected" in message or "no face" in message


def embeddings_from_representations(representations) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for representation in representations:
        embedding = representation.get("embedding")
        if embedding:
            embeddings.append([float(value) for value in embedding])

    return embeddings


def represent_prepared_photo(prepared: PreparedFacePhoto, deepface) -> FaceAnalysisResult:
    if prepared.image_path is None:
        return FaceAnalysisResult(
            photo=prepared.photo,
            file_hash=prepared.file_hash,
            embeddings=[],
            status="error",
            error_message=prepared.error_message,
        )

    try:
        representations = deepface.represent(
            img_path=str(prepared.image_path),
            model_name=FACE_MODEL_NAME,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except Exception as error:
        if is_no_face_error(error):
            return FaceAnalysisResult(
                photo=prepared.photo,
                file_hash=prepared.file_hash,
                embeddings=[],
                status="no_human",
            )
        return FaceAnalysisResult(
            photo=prepared.photo,
            file_hash=prepared.file_hash,
            embeddings=[],
            status="error",
            error_message=str(error),
        )

    embeddings = embeddings_from_representations(representations)
    return FaceAnalysisResult(
        photo=prepared.photo,
        file_hash=prepared.file_hash,
        embeddings=embeddings,
        status="human" if embeddings else "no_human",
    )


def represent_prepared_batch(
    prepared_batch: list[PreparedFacePhoto],
    deepface,
) -> list[FaceAnalysisResult]:
    results: list[FaceAnalysisResult | None] = [None] * len(prepared_batch)
    ready: list[tuple[int, PreparedFacePhoto]] = []

    for index, prepared in enumerate(prepared_batch):
        if prepared.image_path is None:
            results[index] = FaceAnalysisResult(
                photo=prepared.photo,
                file_hash=prepared.file_hash,
                embeddings=[],
                status="error",
                error_message=prepared.error_message,
            )
        else:
            ready.append((index, prepared))

    if not ready:
        return [result for result in results if result is not None]

    try:
        representations_by_photo = deepface.represent(
            img_path=[str(prepared.image_path) for _, prepared in ready],
            model_name=FACE_MODEL_NAME,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except Exception:
        for index, prepared in ready:
            results[index] = represent_prepared_photo(prepared, deepface)
        return [result for result in results if result is not None]

    if len(ready) == 1:
        representations_by_photo = [representations_by_photo]

    for (index, prepared), representations in zip(ready, representations_by_photo):
        embeddings = embeddings_from_representations(representations)
        results[index] = FaceAnalysisResult(
            photo=prepared.photo,
            file_hash=prepared.file_hash,
            embeddings=embeddings,
            status="human" if embeddings else "no_human",
        )

    return [result for result in results if result is not None]


def assign_person_ids(records: list[FaceRecord], dbscan) -> None:
    embeddings: list[list[float]] = []
    embedding_sources: list[tuple[FaceRecord, int]] = []

    for record in records:
        for index, embedding in enumerate(record.embeddings):
            embeddings.append(embedding)
            embedding_sources.append((record, index))

    if not embeddings:
        return

    labels = dbscan(
        metric="cosine",
        eps=FACE_CLUSTER_EPS,
        min_samples=1,
    ).fit_predict(embeddings)

    label_person_ids: dict[int, str] = {}
    for label in labels:
        if int(label) not in label_person_ids:
            label_person_ids[int(label)] = f"person_{len(label_person_ids) + 1:03d}"

    for (record, _), label in zip(embedding_sources, labels):
        person_id = label_person_ids[int(label)]
        if person_id not in record.person_ids:
            record.person_ids.append(person_id)


def write_face_index(photos_dir: Path, records: list[FaceRecord]) -> None:
    index_path = photos_dir / FACE_INDEX_NAME
    payload = {
        "model_name": FACE_MODEL_NAME,
        "detector_backend": FACE_DETECTOR_BACKEND,
        "cluster_eps": FACE_CLUSTER_EPS,
        "photos": [
            {
                "path": str(record.photo),
                "file_hash": record.file_hash,
                "face_count": len(record.embeddings),
                "embeddings": record.embeddings,
                "person_ids": record.person_ids,
                "status": record.status,
                "error_message": record.error_message,
            }
            for record in records
        ],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_face_index(photos_dir: Path) -> list[FaceRecord]:
    index_path = photos_dir / FACE_INDEX_NAME
    if not index_path.exists():
        raise FileNotFoundError(
            f"Face index does not exist: {index_path}. Run faces-index first."
        )

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    records: list[FaceRecord] = []

    for item in payload.get("photos", []):
        photo = Path(item["path"])
        if not photo.exists():
            continue
        if sha256_file(photo) != item.get("file_hash"):
            continue
        records.append(
            FaceRecord(
                photo=photo,
                file_hash=item.get("file_hash", ""),
                embeddings=item.get("embeddings", []),
                person_ids=item.get("person_ids", []),
                status=item.get("status", "human" if item.get("embeddings") else "no_human"),
                error_message=item.get("error_message", ""),
            )
        )

    return records


def write_human_index(photos_dir: Path, records: list[HumanRecord]) -> None:
    index_path = photos_dir / HUMAN_INDEX_NAME
    payload = {
        "detector_backend": HUMAN_DETECTOR_BACKEND,
        "photos": [
            {
                "path": str(record.photo),
                "file_hash": record.file_hash,
                "status": record.status,
                "detector": record.detector,
                "error_message": record.error_message,
            }
            for record in records
        ],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_human_index(photos_dir: Path) -> list[HumanRecord]:
    index_path = photos_dir / HUMAN_INDEX_NAME
    if not index_path.exists():
        raise FileNotFoundError(f"Human index does not exist: {index_path}.")

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    records: list[HumanRecord] = []

    for item in payload.get("photos", []):
        photo = Path(item["path"])
        if not photo.exists():
            continue
        if sha256_file(photo) != item.get("file_hash"):
            continue
        records.append(
            HumanRecord(
                photo=photo,
                file_hash=item.get("file_hash", ""),
                status=item.get("status", "no_human"),
                detector=item.get("detector", payload.get("detector_backend", HUMAN_DETECTOR_BACKEND)),
                error_message=item.get("error_message", ""),
            )
        )

    return records


def face_records_by_hash(records: list[FaceRecord]) -> dict[tuple[Path, str], FaceRecord]:
    return {(record.photo, record.file_hash): record for record in records}


def clamp_face_workers(workers: int) -> int:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    return workers


def clamp_face_batch_size(batch_size: int) -> int:
    if batch_size < 1:
        raise ValueError("batch-size must be at least 1")
    return batch_size


def face_result_to_record(result: FaceAnalysisResult, errors_dir: Path) -> FaceRecord:
    photo = result.photo
    if result.status == "error":
        photo, _ = move_file_to(result.photo, errors_dir)

    return FaceRecord(
        photo=photo,
        file_hash=result.file_hash,
        embeddings=result.embeddings,
        person_ids=[],
        status=result.status,
        error_message=result.error_message,
    )


def human_result_to_record(result: HumanRecord, errors_dir: Path) -> HumanRecord:
    photo = result.photo
    if result.status == "error":
        photo, _ = move_file_to(result.photo, errors_dir)

    return HumanRecord(
        photo=photo,
        file_hash=result.file_hash,
        status=result.status,
        detector=result.detector,
        error_message=result.error_message,
    )


def analyze_human_faces(
    photos_dir: Path,
    dashboard_enabled: bool | None = None,
    label: str = "faces-human",
    workers: int = 1,
    resume: bool = True,
) -> tuple[list[HumanRecord], FaceSummary]:
    workers = clamp_face_workers(workers)
    cache_dir = photos_dir / ".face_cache"
    errors_dir = photos_dir / "errors"
    summary = FaceSummary()
    records: list[HumanRecord] = []
    photos = [
        photo
        for photo in iter_files_recursive(photos_dir)
        if is_photo(photo) and not should_skip_face_file(photo, photos_dir)
    ]
    try:
        existing_records = read_human_index(photos_dir)
    except FileNotFoundError:
        existing_records = []

    existing_by_path = {
        record.photo: record
        for record in existing_records
        if resume and record.status in {"human", "no_human"}
    }
    existing_error_records = [record for record in existing_records if record.status == "error"]

    tasks: list[FacePhotoTask] = []
    for photo in photos:
        existing_record = existing_by_path.get(photo)
        if existing_record is not None:
            records.append(existing_record)
        else:
            tasks.append(FacePhotoTask(photo=photo, file_hash=sha256_file(photo)))

    tracker = ProgressTracker(len(tasks), label, dashboard_enabled)
    tracker.update_details(
        **{
            "Detector": HUMAN_DETECTOR_BACKEND,
            "CPU workers": workers,
            "Prepared": f"0/{len(tasks)}",
            "Queued": "0",
        }
    )

    try:
        if tasks:
            cache_dir.mkdir(parents=True, exist_ok=True)
            completed = 0
            max_pending = max(workers * 8, workers)

            for result in iter_human_analysis_results(tasks, cache_dir, workers, max_pending):
                completed += 1
                tracker.update_details(
                    **{
                        "Detector": HUMAN_DETECTOR_BACKEND,
                        "CPU workers": workers,
                        "Prepared": f"{completed}/{len(tasks)}",
                        "Queued": max(min(max_pending, len(tasks)) - completed, 0),
                    }
                )
                record = human_result_to_record(result, errors_dir)
                records.append(record)

                if record.status == "error":
                    summary.error_photos += 1
                summary.photos_analyzed += 1
                tracker.step(result.photo)
    finally:
        tracker.finish()

    current_paths = {record.photo for record in records}
    records.extend(
        record
        for record in existing_error_records
        if record.photo.exists() and record.photo not in current_paths
    )

    return records, summary


def analyze_photo_faces(
    photos_dir: Path,
    dashboard_enabled: bool | None = None,
    label: str = "faces-index",
    workers: int = 1,
    batch_size: int = DEFAULT_FACE_BATCH_SIZE,
    resume: bool = True,
    source_photos: Sequence[Path] | None = None,
) -> tuple[list[FaceRecord], FaceSummary]:
    workers = clamp_face_workers(workers)
    batch_size = clamp_face_batch_size(batch_size)
    cache_dir = photos_dir / ".face_cache"
    errors_dir = photos_dir / "errors"
    summary = FaceSummary()
    records: list[FaceRecord] = []
    if source_photos is None:
        photos = [
            photo
            for photo in iter_files_recursive(photos_dir)
            if is_photo(photo) and not should_skip_face_file(photo, photos_dir)
        ]
    else:
        photos = sorted(photo for photo in source_photos if is_photo(photo))
    try:
        existing_records = read_face_index(photos_dir)
    except FileNotFoundError:
        existing_records = []

    existing_by_path = {
        record.photo: record
        for record in existing_records
        if resume and record.status in {"human", "no_human"}
    }
    existing_error_records = [record for record in existing_records if record.status == "error"]

    tasks: list[FacePhotoTask] = []
    for photo in photos:
        existing_record = existing_by_path.get(photo)
        if existing_record is not None:
            records.append(existing_record)
            summary.faces_detected += len(existing_record.embeddings)
        else:
            tasks.append(FacePhotoTask(photo=photo, file_hash=sha256_file(photo)))

    tracker = ProgressTracker(len(tasks), label, dashboard_enabled)
    tracker.update_details(
        **{
            "AI models": "1",
            "CPU workers": workers,
            "Batch size": batch_size,
            "Prepared": f"0/{len(tasks)}",
            "Queued": "0",
        }
    )

    try:
        if tasks:
            cache_dir.mkdir(parents=True, exist_ok=True)
            deepface = load_deepface_dependency()
            prepared_count = 0
            batch: list[PreparedFacePhoto] = []
            max_pending = max(workers * batch_size, workers)

            def update_face_details(queued: int) -> None:
                tracker.update_details(
                    **{
                        "AI models": "1",
                        "CPU workers": workers,
                        "Batch size": batch_size,
                        "Prepared": f"{prepared_count}/{len(tasks)}",
                        "Queued": queued,
                    }
                )

            def process_batch(prepared_batch: list[PreparedFacePhoto]) -> None:
                if not prepared_batch:
                    return

                tracker.current = (
                    f"Batch: {prepared_batch[0].photo.name}"
                    if len(prepared_batch) == 1
                    else f"Batch: {prepared_batch[0].photo.name} +{len(prepared_batch) - 1}"
                )
                tracker.refresh()

                for result in represent_prepared_batch(prepared_batch, deepface):
                    record = face_result_to_record(result, errors_dir)
                    records.append(record)

                    if record.status == "error":
                        summary.error_photos += 1
                    summary.faces_detected += len(record.embeddings)
                    summary.photos_analyzed += 1
                    tracker.step(result.photo)

            for prepared in iter_prepared_face_photos(tasks, cache_dir, workers, max_pending):
                prepared_count += 1
                batch.append(prepared)
                update_face_details(len(batch))

                if len(batch) < batch_size:
                    continue

                process_batch(batch)
                batch.clear()
                update_face_details(0)

            if batch:
                update_face_details(len(batch))
                process_batch(batch)
                batch.clear()
                update_face_details(0)
    finally:
        tracker.finish()

    current_paths = {record.photo for record in records}
    records.extend(
        record
        for record in existing_error_records
        if record.photo.exists() and record.photo not in current_paths
    )

    return records, summary


def separate_human_faces(
    folder: str | Path,
    dashboard_enabled: bool | None = None,
    dashboard_label: str = "faces-human",
    workers: int = 1,
    resume: bool = True,
) -> FaceSummary:
    root = resolve_folder(folder)
    photos_dir = root / "photos"
    human_dir = photos_dir / "people"
    no_human_dir = photos_dir / "others"

    if not photos_dir.exists():
        raise FileNotFoundError(f"Photos folder does not exist: {photos_dir}")
    if not photos_dir.is_dir():
        raise NotADirectoryError(f"Photos path is not a folder: {photos_dir}")

    records, summary = analyze_human_faces(
        photos_dir,
        dashboard_enabled,
        dashboard_label,
        workers,
        resume,
    )
    write_human_index(photos_dir, records)

    for record in records:
        if record.status == "human":
            created, renamed = link_file(record.photo, human_dir)
            summary.human_photos += 1
            if created:
                summary.links_created += 1
            if renamed:
                summary.renamed_links += 1
        elif record.status == "no_human":
            created, renamed = link_file(record.photo, no_human_dir)
            summary.no_human_photos += 1
            if created:
                summary.links_created += 1
            if renamed:
                summary.renamed_links += 1

    return summary


def index_face_embeddings(
    folder: str | Path,
    dashboard_enabled: bool | None = None,
    dashboard_label: str = "faces-index",
    workers: int = 1,
    batch_size: int = DEFAULT_FACE_BATCH_SIZE,
    resume: bool = True,
) -> FaceSummary:
    root = resolve_folder(folder)
    photos_dir = root / "photos"
    human_dir = photos_dir / "people"

    if not photos_dir.exists():
        raise FileNotFoundError(f"Photos folder does not exist: {photos_dir}")
    if not photos_dir.is_dir():
        raise NotADirectoryError(f"Photos path is not a folder: {photos_dir}")
    if not human_dir.exists():
        raise FileNotFoundError(
            f"Human photos folder does not exist: {human_dir}. Run faces-human first."
        )

    human_photos = sorted(photo for photo in human_dir.iterdir() if photo.is_file() and is_photo(photo))
    records, summary = analyze_photo_faces(
        photos_dir,
        dashboard_enabled,
        dashboard_label,
        workers,
        batch_size,
        resume,
        source_photos=human_photos,
    )
    write_face_index(photos_dir, records)

    summary.human_photos = len([record for record in records if record.status == "human"])
    return summary


def group_faces(
    folder: str | Path,
    dashboard_enabled: bool | None = None,
    dashboard_label: str = "faces-groups",
) -> FaceSummary:
    root = resolve_folder(folder)
    photos_dir = root / "photos"
    people_dir = photos_dir / "people"
    summary = FaceSummary()

    records = read_face_index(photos_dir)
    dbscan = load_dbscan_dependency()
    assign_person_ids(records, dbscan)
    human_records = [record for record in records if record.status == "human" and record.embeddings]
    tracker = ProgressTracker(len(human_records), dashboard_label, dashboard_enabled)

    try:
        for record in human_records:
            summary.photos_analyzed += 1
            summary.human_photos += 1
            summary.faces_detected += len(record.embeddings)

            for person_id in record.person_ids:
                created, renamed = link_file(record.photo, people_dir / person_id)
                if created:
                    summary.links_created += 1
                if renamed:
                    summary.renamed_links += 1
            tracker.step(record.photo)
    finally:
        tracker.finish()

    summary.person_groups = len(
        {person_id for record in human_records for person_id in record.person_ids}
    )
    write_face_index(photos_dir, records)

    return summary


def print_sort_summary(summary: SortSummary) -> None:
    print("Sort complete")
    print(f"Photos moved: {summary.photos_moved}")
    print(f"Videos moved: {summary.videos_moved}")
    print(f"Other files moved: {summary.others_moved}")
    print(f"PDF files moved from others: {summary.pdfs_moved}")
    print(f"Document files moved from others: {summary.docs_moved}")
    print(f"Temp files moved from others: {summary.temp_moved}")
    print(f"Renamed files due to name conflicts: {summary.renamed_files}")


def print_dedupe_summary(summary: DedupeSummary) -> None:
    print("Dedupe complete")
    print(f"Duplicate photos moved: {summary.duplicate_photos_moved}")
    print(f"Renamed files due to name conflicts: {summary.renamed_files}")


def print_other_summary(summary: OtherSummary) -> None:
    print("Other-file sort complete")
    print(f"PDF files moved: {summary.pdfs_moved}")
    print(f"Document files moved: {summary.docs_moved}")
    print(f"Temp files moved: {summary.temp_moved}")
    print(f"Renamed files due to name conflicts: {summary.renamed_files}")


def print_human_face_summary(summary: FaceSummary) -> None:
    print("Human/no-human face separation complete")
    print(f"Photos analyzed: {summary.photos_analyzed}")
    print(f"Photos with visible faces: {summary.human_photos}")
    print(f"Photos without visible faces: {summary.no_human_photos}")
    print(f"Photos moved to errors: {summary.error_photos}")
    print(f"Faces detected: {summary.faces_detected}")
    print(f"Hard links created: {summary.links_created}")
    print(f"Renamed links due to name conflicts: {summary.renamed_links}")


def print_face_index_summary(summary: FaceSummary) -> None:
    print("Face embedding index complete")
    print(f"Photos analyzed: {summary.photos_analyzed}")
    print(f"Human photos indexed: {summary.human_photos}")
    print(f"Photos moved to errors: {summary.error_photos}")
    print(f"Faces detected: {summary.faces_detected}")


def print_face_group_summary(summary: FaceSummary) -> None:
    print("Face grouping complete")
    print(f"Human photos grouped: {summary.human_photos}")
    print(f"Faces grouped: {summary.faces_detected}")
    print(f"Person groups: {summary.person_groups}")
    print(f"Hard links created: {summary.links_created}")
    print(f"Renamed links due to name conflicts: {summary.renamed_links}")


def print_gpu_check() -> None:
    print("GPU check")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {platform.python_version()}")

    tensorflow_spec = importlib.util.find_spec("tensorflow")
    print(f"tensorflow installed: {'yes' if tensorflow_spec else 'no'}")
    try:
        tensorflow_metal_version = version("tensorflow-metal")
    except PackageNotFoundError:
        tensorflow_metal_version = ""
    print(
        "tensorflow-metal installed: "
        f"{'yes (' + tensorflow_metal_version + ')' if tensorflow_metal_version else 'no'}"
    )

    if tensorflow_spec:
        try:
            import tensorflow as tf

            print(f"TensorFlow version: {tf.__version__}")
            print(f"TensorFlow CPU devices: {tf.config.list_physical_devices('CPU')}")
            print(f"TensorFlow GPU devices: {tf.config.list_physical_devices('GPU')}")
        except Exception as error:
            print(f"TensorFlow check error: {error}")

    print(f"Dashboard GPU visibility: {gpu_usage_snapshot()}")
    if not tensorflow_metal_version:
        print("Apple GPU setup: pip install tensorflow-metal")
        print(
            "Without tensorflow-metal, TensorFlow on this Mac environment is CPU-only. "
            "Even with it installed, not every DeepFace/TensorFlow operation is guaranteed "
            "to run on GPU."
        )
    else:
        print(
            "If TensorFlow fails while loading libmetal_plugin.dylib, use a TensorFlow "
            "version supported by tensorflow-metal. See requirements-metal.txt."
        )


def add_dashboard_arguments(parser: argparse.ArgumentParser) -> None:
    dashboard_group = parser.add_mutually_exclusive_group()
    dashboard_group.add_argument(
        "--dashboard",
        dest="dashboard",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Show a live terminal dashboard.",
    )
    dashboard_group.add_argument(
        "--no-dashboard",
        dest="dashboard",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable the live terminal dashboard.",
    )


def add_human_scan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of fast OpenCV detector worker threads. "
            "DeepFace/TensorFlow is not loaded."
        ),
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="Re-analyze all source photos instead of skipping unchanged indexed photos.",
    )


def add_face_index_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of CPU preparation worker threads, "
            "with no fixed upper limit. The AI model is loaded once."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_FACE_BATCH_SIZE,
        help=(
            "Number of prepared photos to send through the single AI model per batch. "
            f"Default: {DEFAULT_FACE_BATCH_SIZE}."
        ),
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="Re-analyze all source photos instead of skipping unchanged indexed photos.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sort photos/videos/documents, dedupe photos, and group photos by visible faces."
    )
    add_dashboard_arguments(parser)
    subparsers = parser.add_subparsers(dest="command")

    sort_parser = subparsers.add_parser(
        "sort", help="Move photos, videos, and other files into separate folders."
    )
    sort_parser.add_argument("folder", help="Folder to organize recursively.")
    add_dashboard_arguments(sort_parser)

    dedupe_parser = subparsers.add_parser(
        "dedupe", help="Move exact duplicate photos from photos/ into duplicates/."
    )
    dedupe_parser.add_argument("folder", help="Folder containing the photos/ folder.")
    add_dashboard_arguments(dedupe_parser)

    other_parser = subparsers.add_parser(
        "sort-others",
        aliases=["others"],
        help="Move files from others/ into others/pdf/, others/docs/, and others/temp/.",
    )
    other_parser.add_argument("folder", help="Folder containing the others/ folder.")
    add_dashboard_arguments(other_parser)

    faces_human_parser = subparsers.add_parser(
        "faces-human",
        aliases=["human"],
        help="Separate photos into photos/people/, photos/others/, and photos/errors/.",
    )
    faces_human_parser.add_argument("folder", help="Folder containing the photos/ folder.")
    add_dashboard_arguments(faces_human_parser)
    add_human_scan_arguments(faces_human_parser)

    faces_index_parser = subparsers.add_parser(
        "faces-index",
        aliases=["faces-embeddings", "embeddings"],
        help="Create expensive face embeddings for human photos in photos/people/.",
    )
    faces_index_parser.add_argument("folder", help="Folder containing the photos/people/ folder.")
    add_dashboard_arguments(faces_index_parser)
    add_face_index_arguments(faces_index_parser)

    faces_groups_parser = subparsers.add_parser(
        "faces-groups",
        aliases=["groups"],
        help="Group same-person photos from the existing face index into photos/people/.",
    )
    faces_groups_parser.add_argument("folder", help="Folder containing the photos/ face index.")
    add_dashboard_arguments(faces_groups_parser)

    subparsers.add_parser(
        "gpu-check",
        help="Print TensorFlow and dashboard GPU diagnostics.",
    )

    return parser


def run_interactive_menu(input_func: Callable[[str], str] = input) -> int:
    print("Photo Filters")
    print("1. Sort photos, videos, and other files")
    print("2. Move duplicate photos")
    print("3. Sort PDFs and docs inside others")
    print("4. Separate human and no-human photos")
    print("5. Create face embedding index")
    print("6. Group same people")
    print("7. GPU check")
    print("8. Exit")

    while True:
        choice = input_func("Select option: ").strip().lower()

        if choice in {"1", "sort"}:
            folder = input_func("Enter folder path: ").strip()
            print_sort_summary(sort_media(folder, None))
            return 0

        if choice in {"2", "dedupe", "duplicate", "duplicates"}:
            folder = input_func("Enter folder path: ").strip()
            print_dedupe_summary(dedupe_photos(folder, None))
            return 0

        if choice in {"3", "sort-others", "others", "pdf", "docs"}:
            folder = input_func("Enter folder path: ").strip()
            print_other_summary(sort_others(folder, None))
            return 0

        if choice in {"4", "faces-human", "human"}:
            folder = input_func("Enter folder path: ").strip()
            print_human_face_summary(separate_human_faces(folder, None))
            return 0

        if choice in {"5", "faces-index", "faces-embeddings", "embeddings", "index"}:
            folder = input_func("Enter folder path: ").strip()
            print_face_index_summary(index_face_embeddings(folder, None))
            return 0

        if choice in {"6", "faces-groups", "groups", "people", "persons"}:
            folder = input_func("Enter folder path: ").strip()
            print_face_group_summary(group_faces(folder, None))
            return 0

        if choice in {"7", "gpu-check", "gpu"}:
            print_gpu_check()
            return 0

        if choice in {"8", "exit", "quit", "q"}:
            print("Exit")
            return 0

        print("Invalid option. Please choose 1, 2, 3, 4, 5, 6, 7, or 8.")


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        try:
            return run_interactive_menu()
        except (FileNotFoundError, NotADirectoryError, OSError, ImportError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

    parser = build_parser()
    args = parser.parse_args(argv)
    dashboard_enabled = getattr(args, "dashboard", None)

    try:
        if args.command == "sort":
            print_sort_summary(sort_media(args.folder, dashboard_enabled))
        elif args.command == "dedupe":
            print_dedupe_summary(dedupe_photos(args.folder, dashboard_enabled))
        elif args.command in {"sort-others", "others"}:
            print_other_summary(sort_others(args.folder, dashboard_enabled))
        elif args.command in {"faces-human", "human"}:
            print_human_face_summary(
                separate_human_faces(
                    args.folder,
                    dashboard_enabled,
                    workers=args.workers,
                    resume=args.resume,
                )
            )
        elif args.command in {"faces-index", "faces-embeddings", "embeddings"}:
            print_face_index_summary(
                index_face_embeddings(
                    args.folder,
                    dashboard_enabled,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    resume=args.resume,
                )
            )
        elif args.command in {"faces-groups", "groups"}:
            print_face_group_summary(group_faces(args.folder, dashboard_enabled))
        elif args.command == "gpu-check":
            print_gpu_check()
        else:
            parser.print_help()
    except (FileNotFoundError, NotADirectoryError, OSError, ImportError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
