"""fusion.data imports without the private dataset and fails closed on first data access."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _run(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, CHATGPHISH_DATA_ROOT=str(tmp_path / "no_dataset_here"))
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=300)


def test_import_without_dataset_succeeds(tmp_path):
    result = _run("import fusion.data, fusion.report_data; print('IMPORT_OK')", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout


def test_data_access_without_dataset_raises(tmp_path):
    code = (
        "from fusion import data\n"
        "try:\n"
        "    data.load_dev()\n"
        "except FileNotFoundError as error:\n"
        "    print('RAISED', 'chatgphish_loader.py' in str(error))\n"
    )
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "RAISED True" in result.stdout
