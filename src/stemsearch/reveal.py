"""Open the system file manager with a file selected."""

from __future__ import annotations

import os
import subprocess
import sys


def reveal_command(path: str, platform: str = sys.platform) -> str | list[str]:
    if platform == "win32":
        # A string, not a list: explorer needs exactly /select,"path", which list quoting can't produce.
        # Windows file names cannot contain double quotes, so the path cannot break out.
        return f'explorer /select,"{path}"'
    if platform == "darwin":
        return ["open", "-R", path]
    return ["xdg-open", os.path.dirname(path)]  # no standard way to select a file on Linux


def reveal(path: str) -> None:
    subprocess.Popen(reveal_command(path))  # not waited for: explorer's exit code is meaningless
