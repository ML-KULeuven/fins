import re
import subprocess
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def _fake_urlretrieve(payload: bytes, calls: list):
    """Return a urlretrieve stand-in that writes *payload* and records each target."""

    def fake(url, filename=None, *args, **kwargs):
        calls.append((url, Path(filename)))
        Path(filename).write_bytes(payload)
        return filename, None

    return fake


def test_download_url_skips_existing_file(tmp_path, monkeypatch):
    from experiments.utils import download_url

    target = tmp_path / "data.bin"
    target.write_bytes(b"old")
    calls = []
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"new", calls))

    result = download_url("https://example.org/data.bin", target)

    assert calls == []
    assert Path(result) == target
    assert target.read_bytes() == b"old"


def test_download_url_writes_temporary_file_then_renames(tmp_path, monkeypatch):
    from experiments.utils import download_url

    target = tmp_path / "nested" / "data.bin"
    calls = []
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"new", calls))

    result = download_url("https://example.org/data.bin", target)

    assert len(calls) == 1
    assert calls[0][0] == "https://example.org/data.bin"
    assert calls[0][1] != target
    assert calls[0][1].parent == target.parent
    assert Path(result) == target
    assert target.read_bytes() == b"new"
    assert sorted(p.name for p in target.parent.iterdir()) == ["data.bin"]


def test_download_url_failure_names_url_and_leaves_nothing(tmp_path, monkeypatch):
    from experiments.utils import download_url

    def broken(url, filename=None, *args, **kwargs):
        Path(filename).write_bytes(b"partial")
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(urllib.request, "urlretrieve", broken)
    target = tmp_path / "data.bin"

    with pytest.raises(RuntimeError, match=re.escape("https://example.org/data.bin")):
        download_url("https://example.org/data.bin", target)

    assert list(tmp_path.iterdir()) == []


def test_download_url_rejects_md5_mismatch(tmp_path, monkeypatch):
    from experiments.utils import download_url

    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"new", []))
    target = tmp_path / "data.bin"

    with pytest.raises(RuntimeError, match=re.escape("https://example.org/data.bin")):
        download_url("https://example.org/data.bin", target, md5="0" * 32)

    assert list(tmp_path.iterdir()) == []


def test_download_url_prints_one_line(tmp_path, monkeypatch, capsys):
    from experiments.utils import download_url

    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"new", []))

    download_url("https://example.org/data.bin", tmp_path / "data.bin")

    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert "https://example.org/data.bin" in lines[0]


def test_extract_archive_unpacks_zip_and_tar_gz(tmp_path):
    from experiments.utils import extract_archive

    source = tmp_path / "source.txt"
    source.write_text("hello")

    zipped = tmp_path / "a.zip"
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.write(source, "inner/source.txt")

    tarred = tmp_path / "a.tar.gz"
    with tarfile.open(tarred, "w:gz") as archive:
        archive.add(source, "inner/source.txt")

    extract_archive(zipped, tmp_path / "from_zip")
    extract_archive(tarred, tmp_path / "from_tar")

    assert (tmp_path / "from_zip" / "inner" / "source.txt").read_text() == "hello"
    assert (tmp_path / "from_tar" / "inner" / "source.txt").read_text() == "hello"


def test_extract_archive_rejects_unknown_suffix(tmp_path):
    from experiments.utils import extract_archive

    archive = tmp_path / "a.rar"
    archive.write_bytes(b"")

    with pytest.raises(ValueError):
        extract_archive(archive, tmp_path / "out")


@pytest.mark.parametrize(
    "path",
    [
        "experiments/warcraft/data/12x12/train_maps.npy",
        "experiments/warcraft/data/30x30/train_maps_part0.npy",
        "experiments/warcraft/data/warcraft_maps.tar.gz",
        "experiments/warcraft/data/warcraft_maps.tar.gz.part",
        "experiments/warcraft/data/.extract-warcraft/12x12/train_maps.npy",
        "experiments/visudo/data/ViSudo-PC_dimension::4_datasets::mnist_strategy::simple.zip",
        "experiments/visudo/data/ViSudo-PC_dimension::4_datasets::mnist_strategy::simple.zip.part",
        "experiments/visudo/data/ViSudo-PC_dimension::4_datasets::mnist_strategy::simple/dimension::4/x.txt",
        "experiments/visudo/data/.extract-ViSudo-PC_dimension::4_datasets::mnist_strategy::simple/x.txt",
    ],
)
def test_gitignore_covers_downloaded_data(path):
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path], cwd=REPO, check=False
    )

    assert ignored.returncode == 0, f"{path} is not gitignored"


def _download_context(tmp_path, monkeypatch, **kwargs):
    """Run download_url offline and return the SSL context it installed."""
    from experiments.utils import download_url

    contexts = []

    class RecordingHandler(urllib.request.HTTPSHandler):
        def __init__(self, *args, context=None, **handler_kwargs):
            contexts.append(context)
            super().__init__(*args, context=context, **handler_kwargs)

    monkeypatch.setattr(urllib.request, "HTTPSHandler", RecordingHandler)
    monkeypatch.setattr(urllib.request, "install_opener", lambda opener: None)
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"x", []))

    download_url("https://example.org/data.bin", tmp_path / "data.bin", **kwargs)

    return contexts[0]


def test_download_url_verifies_certificates_by_default(tmp_path, monkeypatch):
    import ssl

    context = _download_context(tmp_path, monkeypatch)

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname


def test_download_url_can_skip_certificate_verification(tmp_path, monkeypatch):
    import ssl

    context = _download_context(tmp_path, monkeypatch, verify=False)

    assert context.verify_mode == ssl.CERT_NONE
    assert not context.check_hostname
