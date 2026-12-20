"""Launch an isolated TierStatisticsPanel for UI dogfooding.

Usage:
    python demo_tier_statistics.py path/to/uswest_peaks_tiers_stats.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMainWindow
from tier_statistics_panel import TierStatisticsPanel


def main() -> int:
    """Open a standalone window containing the tier statistics panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_report", type=Path, help="GeoTier statistics JSON report")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = QMainWindow()
    panel = TierStatisticsPanel()
    panel.load_statistics(args.json_report)
    window.setCentralWidget(panel)
    window.setWindowTitle("GeoTier Statistics — Preview")
    window.resize(950, 760)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
