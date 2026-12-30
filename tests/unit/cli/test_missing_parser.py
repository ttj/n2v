"""`n2v verify` where the official parser of VNN-LIB is not installed. This file does not import it."""

import subprocess
import sys
import tomllib
from pathlib import Path

from n2v.cli import vnnlib_cli

REPO = Path(__file__).resolve().parents[3]


def _command(first_line):
    """`n2v verify` in a process of its own that starts with `first_line`."""
    code = f"import sys; {first_line}\nfrom n2v.cli.vnnlib_cli import main\nsys.exit(main(['verify', 'q.vnnlib']))"
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, text=True, capture_output=True, timeout=120)


def test_a_missing_parser_is_one_message():
    """One line that names the package, its versions and the command to install it, and no traceback."""
    done = _command("sys.modules['vnnlib'] = None")
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr == ("n2v: error: n2v verify reads a query with the package vnnlib, which is not installed. "
                           "Install it with: pip install 'vnnlib>=1.0.2,<2'\n")
    assert vnnlib_cli.PARSER in tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["dependencies"]


def test_a_parser_that_does_not_load_keeps_its_error(tmp_path):
    (tmp_path / "vnnlib.py").write_text("raise ImportError('a library that vnnlib needs')\n")
    done = _command(f"sys.path.insert(0, {str(tmp_path)!r})")
    assert (done.returncode, done.stdout) == (1, "")
    assert "a library that vnnlib needs" in done.stderr and "Traceback" in done.stderr
