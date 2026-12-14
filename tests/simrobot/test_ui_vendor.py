"""The 3D view's three.js is a pinned local download: setup.sh, the server and the page must agree on it."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from humanoid_arc_bme.isaac.ui import server

ROOT = Path(__file__).resolve().parents[2]


def test_setup_server_and_page_agree():
    setup = (ROOT / "setup.sh").read_text()
    assert f'THREE_VERSION="{server.THREE_DIR.name.removeprefix("three-")}"' in setup
    for name in server.THREE_FILES:
        assert f" {name}\n" in setup
    page = server.page_html()                                        # the shared page plus the import map only this server adds
    assert '"three": "/vendor/three/build/three.module.js"' in page
    assert "cdn.jsdelivr.net" not in page and "cdn.jsdelivr.net" not in (server.STATIC / "view3d.js").read_text()
    assert "importmap" not in (server.STATIC / "index.html").read_text()  # the robot's CSP (script-src 'self') would refuse an inline map


def test_server_serves_only_the_listed_files(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    for name in (*server.THREE_FILES, "other.js"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("export {};")
    monkeypatch.setattr(server, "THREE_DIR", tmp_path)
    client = TestClient(server.create_ui_app(MagicMock(), "token"))
    for name in server.THREE_FILES:
        got = client.get(f"/vendor/three/{name}")
        assert got.status_code == 200 and got.headers["content-type"].startswith("application/javascript")
    assert client.get("/vendor/three/other.js").status_code == 404
    (tmp_path / server.THREE_FILES[0]).unlink()
    assert client.get(f"/vendor/three/{server.THREE_FILES[0]}").status_code == 404
