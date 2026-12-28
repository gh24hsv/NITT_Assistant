"""The synthetic corpus used by the integration tests (no real NITT content)."""

from __future__ import annotations

RUN = "test-run-1"
DOCS = {
    "https://www.nitt.edu/hostel/": (
        "# Hostel procedure\n1. Submit form HX101 to the warden\n2. Pay at the counter\n"
        "However, changes are frozen during examinations\n# Mess\nBreakfast is served early"
    ),
    "https://www.nitt.edu/library/": "# Library\nThe library lends books to JoSAA students",
    "https://www.nitt.edu/scan.pdf": "QUARANTINE scanned page with unreadable text",
    "https://www.nitt.edu/broken.pdf": "FAIL corrupted document",
    # same bytes as /library/ at another URL: a distinct source, fetch and version
    "https://nitt.edu/library/": "# Library\nThe library lends books to JoSAA students",
}
