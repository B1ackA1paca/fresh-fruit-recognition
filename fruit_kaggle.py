"""Загрузка четырёхклассового экспорта segment из Kaggle."""

import fcntl
import json
import re
import zlib
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from download_open_images import file_stamp, write_atomic
from fruit_data import fingerprint, read_json, write_json
from fruit_progress import report


DATASET = "gusevatr/fruit-4plus-classes"
VERSION = 1
DATASET_KEY = f"{DATASET.replace('/', '-')}-v{VERSION}"
ARCHIVE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber={VERSION}"
PREFIX = ("fruit-yolo-kaggle", "segment")


class ArchiveRanges:
    """Seekable reader for the ZIP directory and the locally cached segment range."""

    def __init__(self, session):
        self.session = session
        self.position = 0
        self.size = None
        self.local = None
        with self.response(0, 1):
            pass

    @contextmanager
    def response(self, start, stop):
        try:
            with self.session.get(
                ARCHIVE_URL, headers={"Range": f"bytes={start}-{stop - 1}"},
                stream=True, timeout=(10, 25),
            ) as response:
                if response.status_code in (401, 403):
                    raise OSError("Kaggle отклонил доступ. Проверь токен и доступ к датасету.")
                content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or content_range is None:
                    raise OSError(f"Kaggle не вернул запрошенный диапазон ZIP (HTTP {response.status_code}).")
                first, last, size = map(int, content_range.groups())
                if (first, last) != (start, stop - 1) or self.size not in (None, size):
                    raise OSError("Kaggle вернул другой диапазон ZIP. Повтори загрузку.")
                self.size = size
                yield response
        except requests.RequestException:
            raise OSError("Соединение с Kaggle прервалось.") from None

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, length=-1):
        start = self.position
        stop = self.size if length < 0 else min(start + length, self.size)
        if stop <= start:
            return b""
        if self.local is not None:
            segment_start, segment_stop, file = self.local
            if not segment_start <= start < stop <= segment_stop:
                raise BadZipFile("Файл выходит за границы скачанного экспорта segment.")
            file.seek(start - segment_start)
            data = file.read(stop - start)
        else:
            with self.response(start, stop) as response:
                data = response.content
        if len(data) != stop - start:
            raise OSError("Kaggle вернул неполный диапазон ZIP.")
        self.position = stop
        return data


def download_range(remote, path, start, stop, progress):
    size = stop - start
    label = "Kaggle · архив segment"
    if path.exists() and path.stat().st_size > size:
        path.unlink()
    for attempt in range(1, 4):
        done = path.stat().st_size if path.exists() else 0
        report(progress, label, done, size, "bytes", detail=f"Попытка {attempt}/3")
        if done == size:
            return
        try:
            with remote.response(start + done, stop) as response, path.open("ab") as file:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    file.write(chunk)
                    done += len(chunk)
                    report(progress, label, done, size, "bytes")
        except OSError as error:
            if attempt == 3:
                raise OSError(f"{error} Получено {done / 1e6:.1f} из {size / 1e6:.1f} МБ. Повтори ячейку.") from None
        if done == size:
            return
    raise OSError("Диапазон Kaggle скачался не полностью. Повтори ячейку для докачки.")


def segment_members(archive):
    entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
    selected = []
    for index, entry in enumerate(entries):
        parts = PurePosixPath(entry.filename).parts
        if parts[:2] == PREFIX and not entry.is_dir():
            path = PurePosixPath(*parts[2:])
            if not path.parts or ".." in path.parts or "\\" in str(path):
                raise BadZipFile("Недопустимый путь в экспорте segment.")
            selected.append((index, path, entry))
    if not any(path == PurePosixPath("data.yaml") for _, path, _ in selected):
        raise BadZipFile("В экспорте segment отсутствует data.yaml.")
    first, last = selected[0][0], selected[-1][0]
    stop = entries[last + 1].header_offset if last + 1 < len(entries) else archive.fp.size
    return entries[first].header_offset, stop, [(path, entry) for _, path, entry in selected]


def _extract(archive, members, root, progress):
    receipts = {}
    for index, (relative, entry) in enumerate(members, 1):
        path = root / relative
        previous = path.read_bytes() if path.is_file() and path.stat().st_size == entry.file_size else None
        if previous is None or zlib.crc32(previous) != entry.CRC:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(path, archive.read(entry))
        receipts[relative.as_posix()] = file_stamp(path)
        report(progress, "Kaggle · распаковка и CRC", index, len(members), "файлов")
    return receipts


def download_segment(cache, progress=None):
    """Return a verified local YOLO-seg export, downloading only its ZIP range."""
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / "segment"
    ready = cache / "segment-ready.json"
    with (cache / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = read_json(ready, {})
        try:
            valid = receipts and all(file_stamp(root / path) == stamp for path, stamp in receipts.items())
        except FileNotFoundError:
            valid = False
        if valid:
            report(progress, "Kaggle · экспорт проверен в кэше", len(receipts), len(receipts), "файлов")
            return root

        from kagglesdk.kaggle_env import get_access_token_from_env

        token, _ = get_access_token_from_env()
        report(progress, "Kaggle · читаю каталог ZIP")
        with requests.Session() as session:
            session.headers["Accept-Encoding"] = "identity"
            if token:
                session.headers["Authorization"] = f"Bearer {token}"
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
            )))
            remote = ArchiveRanges(session)
            with ZipFile(remote) as archive:
                start, stop, members = segment_members(archive)
                archive_key = fingerprint([remote.size, start, stop, [entry.CRC for _, entry in members]])
                partial = cache / f"segment-{archive_key}.zip.part"
                for attempt in range(2):
                    download_range(remote, partial, start, stop, progress)
                    try:
                        with partial.open("rb") as file:
                            remote.local = (start, stop, file)
                            receipts = _extract(archive, members, root, progress)
                        break
                    except (BadZipFile, zlib.error):
                        partial.unlink(missing_ok=True)
                        if attempt:
                            raise
                write_json(ready, receipts)
                partial.unlink(missing_ok=True)
    return root


def segment_manifest(progress=None):
    """Return original image IDs and object annotations for photos in segment."""
    import kagglehub

    report(progress, "Kaggle · манифест объектов")
    path = Path(kagglehub.dataset_download(
        f"{DATASET}/versions/{VERSION}", path="fruit-yolo-kaggle/metadata/manifest.jsonl",
    ))
    photos = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            export = row["exports"].get("segment")
            if export:
                photos[export["image"].removeprefix("segment/")] = row
    report(progress, "Kaggle · манифест объектов", len(photos), len(photos), "фото")
    return path, photos
