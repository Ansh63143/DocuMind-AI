"""Regression tests ensuring services and components have no circular imports."""

import subprocess
import sys
from pathlib import Path

import pytest

DOCUMIND_ROOT = Path(__file__).resolve().parent.parent

_SERVICE_MODULES: tuple[str, ...] = (
    "services.assessment_service",
    "services.auth_service",
    "services.embedding_service",
    "services.flashcard_service",
    "services.gemini_service",
    "services.pdf_processor",
    "services.quiz_service",
    "services.retriever",
    "services.session_persistence",
    "services.summary_service",
    "services.text_chunker",
)


@pytest.mark.parametrize(
    "target_module",
    ("services.assessment_service", "services.retriever", "services.gemini_service", "app"),
)
def test_critical_modules_import_cleanly_in_fresh_process(target_module: str) -> None:
    """Import critical modules in isolation in a fresh Python process without KeyError."""
    code = f"import importlib; m = importlib.import_module({target_module!r}); assert m.__name__ == {target_module!r}"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(DOCUMIND_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Failed importing {target_module}: {proc.stderr}"


def test_every_service_module_imports_after_sys_modules_eviction() -> None:
    """Simulate Streamlit LocalSourcesWatcher evicting services.* and re-importing in any order."""
    script = f"""
import importlib, sys
modules = {list(_SERVICE_MODULES)!r}
for target_module in modules:
    for mod_name in list(sys.modules):
        if mod_name == "services" or mod_name.startswith("services."):
            sys.modules.pop(mod_name, None)
    mod = importlib.import_module(target_module)
    assert mod.__name__ == target_module
    assert target_module in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(DOCUMIND_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Eviction re-import failed: {proc.stderr}"


def test_lazy_package_exports_and_reload_eviction_safety() -> None:
    """Verify services/__init__.py and components/__init__.py lazy exports work cleanly."""
    script = """
import importlib, sys
import components
import services

assert services.AssessmentService is not None
assert services.HybridRetriever is not None
assert services.GeminiService is not None
assert services.SessionCookieManager is not None
assert components.render_auth_page is not None
assert components.render_flashcards_page is not None

for mod_name in list(sys.modules):
    if mod_name == "services" or mod_name.startswith("services."):
        sys.modules.pop(mod_name, None)

assessment_mod = importlib.import_module("services.assessment_service")
retriever_mod = importlib.import_module("services.retriever")
assert hasattr(assessment_mod, "AssessmentService")
assert hasattr(retriever_mod, "HybridRetriever")
assert "services.assessment_service" in sys.modules
assert "services.retriever" in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(DOCUMIND_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Lazy export/eviction check failed: {proc.stderr}"
