# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Reuse the guide worker; prefer its query over the controller for OS OOM kills."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    Path("/proc/self/oom_score_adj").write_text("500\n")
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "guide-26b5caba/worker.py"),
        run_name="__main__",
    )
