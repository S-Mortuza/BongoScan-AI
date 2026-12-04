"""Execute every notebook code cell through the dependency-light smoke path."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / "BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb"


def _install_display_stub() -> None:
    if "IPython.display" in sys.modules:
        return
    display_module = types.ModuleType("IPython.display")

    def display(value: object) -> None:
        print(f"[display] {type(value).__name__}")

    display_module.display = display
    ipython_module = types.ModuleType("IPython")
    ipython_module.display = display_module
    ipython_module.get_ipython = lambda: None
    ipython_module.version_info = (9, 0, 0)
    sys.modules["IPython"] = ipython_module
    sys.modules["IPython.display"] = display_module


def validate_notebook() -> dict[str, object]:
    runtime_temporary = tempfile.TemporaryDirectory(prefix="bongoscan_notebook_state_")
    os.environ["BONGOSCAN_OFFLINE_SMOKE"] = "1"
    os.environ["BONGOSCAN_NOTEBOOK_SKIP_PACKAGING"] = "1"
    os.environ["BONGOSCAN_RUN_MODE"] = "DEMO"
    os.environ["BONGOSCAN_PERSISTENT_ROOT"] = runtime_temporary.name
    os.environ["BONGOSCAN_LOCAL_ROOT"] = str(Path(runtime_temporary.name) / "local")
    os.environ["MPLBACKEND"] = "Agg"
    cache = PROJECT_ROOT / "outputs" / "matplotlib_cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    os.chdir(PROJECT_ROOT)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    _install_display_stub()

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    forbidden = ("build_final_report.py", "build_final_slides.py", ".docx", ".pptx", ".pdf")
    notebook_source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook.get("cells", [])
    ).lower()
    found_forbidden = [token for token in forbidden if token in notebook_source]
    if found_forbidden:
        raise RuntimeError(f"Code-only notebook contains document-generation tokens: {found_forbidden}")
    namespace: dict[str, object] = {"__name__": "__notebook_validation__"}
    executed: list[int] = []
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)
        except Exception as error:
            raise RuntimeError(f"Notebook code cell {index} failed: {error}") from error
        executed.append(index)

    extractor = namespace.get("safe_extract_project")
    if not callable(extractor):
        raise RuntimeError("Notebook ZIP traversal guard was not defined")
    with tempfile.TemporaryDirectory(prefix="bongoscan_zip_guard_") as temporary:
        root = Path(temporary)
        malicious = root / "malicious.zip"
        with zipfile.ZipFile(malicious, "w") as archive:
            archive.writestr("../escape.txt", "blocked")
        guard_rejected = False
        try:
            extractor(malicious, root / "extract")
        except ValueError:
            guard_rejected = True
        if not guard_rejected:
            raise RuntimeError("Notebook ZIP traversal guard accepted an unsafe member")

    report = {
        "status": "passed",
        "notebook": NOTEBOOK.name,
        "executed_code_cells": executed,
        "offline_smoke": True,
        "code_only_scope": True,
        "zip_traversal_guard": "passed",
        "final_packaging_skipped": True,
    }
    output = PROJECT_ROOT / "results" / "notebook_offline_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    runtime_temporary.cleanup()
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate_notebook()
