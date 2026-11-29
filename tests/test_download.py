"""Tests the FIgLib downloader against a fake HPWREN Tar directory served locally."""

import functools
import http.server
import tarfile
import threading

import pytest

from scripts import download_figlib


@pytest.fixture
def fake_hpwren(fake_figlib, tmp_path):
    """Serve fake_figlib's sequences as .tgz files with an Apache-style index page."""
    site = tmp_path / "site" / "Tar"
    site.mkdir(parents=True)
    links = []
    for seq in sorted(p for p in fake_figlib.iterdir() if p.is_dir()):
        archive = site / f"{seq.name}.tgz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(seq, arcname=seq.name)                       # folder/frames.jpg
            (seq / "preview.mp4").write_bytes(b"not a real video")
            tar.add(seq / "preview.mp4", arcname=f"{seq.name}/preview.mp4")
        links.append(f'<br><a href={archive.name}>{archive.name}</a>')  # unquoted, like HPWREN
    (site / "index.html").write_text("<html><body>" + "<br>".join(links) +
                                     '<a href="../">Parent</a><a href="?C=M;O=A">sort</a></body></html>')

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site.parent))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/Tar/index.html"
    server.shutdown()


def test_manifest_then_download(fake_hpwren, tmp_path):
    manifest = tmp_path / "manifest.txt"
    out = tmp_path / "data"
    assert download_figlib.main(["--make-manifest", "4", "--manifest", str(manifest),
                                 "--index-url", fake_hpwren]) == 0
    entries = download_figlib.read_manifest(manifest)
    assert len(entries) == 4 and all(e.endswith(".tgz") for e in entries)

    # Same seed -> same picks (everyone gets the same fires)
    manifest2 = tmp_path / "manifest2.txt"
    download_figlib.main(["--make-manifest", "4", "--manifest", str(manifest2), "--index-url", fake_hpwren])
    assert download_figlib.read_manifest(manifest2) == entries

    assert download_figlib.main(["--manifest", str(manifest), "--out", str(out),
                                 "--index-url", fake_hpwren]) == 0
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    assert len(folders) == 4
    for f in folders:
        assert len(list(f.glob("*.jpg"))) == 8
        assert not list(f.glob("*.mp4"))

    # Re-running skips what's already there
    assert download_figlib.main(["--manifest", str(manifest), "--out", str(out),
                                 "--index-url", fake_hpwren]) == 0


def test_download_feeds_the_audit(fake_hpwren, tmp_path):
    from scripts import audit_dataset

    manifest = tmp_path / "m.txt"
    out = tmp_path / "data"
    download_figlib.main(["--make-manifest", "10", "--manifest", str(manifest), "--index-url", fake_hpwren])
    download_figlib.main(["--manifest", str(manifest), "--out", str(out), "--index-url", fake_hpwren])
    code = audit_dataset.main(["--data", str(out), "--report", str(tmp_path / "a.md"),
                               "--index-out", str(tmp_path / "i.csv")])
    assert code == 0
    assert "| Images | 80 |" in (tmp_path / "a.md").read_text(encoding="utf-8")


def test_missing_manifest(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        download_figlib.main(["--manifest", str(tmp_path / "nope.txt")])


def test_bad_archive_is_reported(fake_hpwren, tmp_path):
    manifest = tmp_path / "m.txt"
    manifest.write_text("does-not-exist.tgz\n")
    assert download_figlib.main(["--manifest", str(manifest), "--out", str(tmp_path / "d"),
                                 "--index-url", fake_hpwren]) == 1


def test_parses_real_hpwren_index_format(tmp_path):
    """Snippet copied from the real Tar/index.html (unquoted hrefs)."""
    page = tmp_path / "index.html"
    page.write_text(
        "<html><p>Tar directory for 529 image sequences\n"
        "<p>Available tar files  for fire ignition sequences:\n"
        "<br><a href=20160604_FIRE_rm-n-mobo-c.tgz>20160604_FIRE_rm-n-mobo-c.tgz</a>\n"
        "<br><a href=20160604_FIRE_smer-tcs3-mobo-c.tgz>20160604_FIRE_smer-tcs3-mobo-c.tgz</a>\n"
        '<br><a href="20160619_FIRE_lp-e-iqeye.tgz">quoted</a>\n'
    )
    names = download_figlib.list_sequences(page.as_uri())
    assert names == ["20160604_FIRE_rm-n-mobo-c|.tgz", "20160604_FIRE_smer-tcs3-mobo-c|.tgz",
                     "20160619_FIRE_lp-e-iqeye|.tgz"]
