from pathlib import Path

from backend import main

ROOT = Path(__file__).parent.parent


def test_backend_binds_to_loopback_by_default(monkeypatch):
    monkeypatch.delenv("LLM_DELIBERATE_HOST", raising=False)

    assert main.get_bind_host() == "127.0.0.1"


def test_backend_bind_host_requires_explicit_override(monkeypatch):
    monkeypatch.setenv("LLM_DELIBERATE_HOST", "192.0.2.10")

    assert main.get_bind_host() == "192.0.2.10"


def test_launchers_do_not_expose_services_on_all_interfaces():
    sources = {
        "backend/main.py": (ROOT / "backend" / "main.py").read_text(),
        "start.sh": (ROOT / "start.sh").read_text(),
        "frontend/vite.config.js": (ROOT / "frontend" / "vite.config.js").read_text(),
    }

    for name, source in sources.items():
        assert "0.0.0.0" not in source, name
    assert "-m backend.main" in sources["start.sh"]
    assert "host: '127.0.0.1'" in sources["frontend/vite.config.js"]
