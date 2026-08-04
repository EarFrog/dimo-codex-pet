#!/usr/bin/env python3
"""Run the existing full-frame Dimo audit against the stabilized frame root."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
SOURCE_RUN = WORKSPACE / "dimo-high-frame-repair-run-20260802"
sys.path.insert(0, str(SOURCE_RUN))

import audit_rife_frames as audit  # noqa: E402


audit.FRAMES = ROOT / "frames" / "stabilized"
audit.QA = ROOT / "qa"
audit.main()
