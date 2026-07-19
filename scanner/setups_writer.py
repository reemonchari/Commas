"""Module 15 -- serializes SetupRecord rows to setups.csv.

Responsibility: write (or append) SetupRecord instances to a CSV file with a
stable column order and plain (non-scientific) float formatting. No
detection or scoring logic lives here.
"""

from __future__ import annotations

import csv
import os
from dataclasses import fields
from typing import List

from .models import SetupRecord

_COLUMNS = [f.name for f in fields(SetupRecord)]


class SetupsWriter:
    """Writes SetupRecord rows to a CSV file with a fixed column order."""

    def _format_value(self, value) -> str:
        """Formats one field value for a CSV cell: floats are plain decimal
        (no scientific notation), enums/booleans/None render simply, and
        everything else falls back to the flattened `to_dict()`
        representation the record already provides."""

        if value is None:
            return ""
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    def _row_dict(self, record: SetupRecord) -> dict:
        flat = record.to_dict()
        return {col: self._format_value(flat[col]) for col in _COLUMNS}

    def write(self, records: List[SetupRecord], path: str) -> None:
        """Writes `records` to `path`, overwriting any existing file.

        Args:
            records: The SetupRecord rows to write, in the given order.
            path: Destination CSV path.
        """

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_COLUMNS)
            writer.writeheader()
            for record in records:
                writer.writerow(self._row_dict(record))

    def append(self, record: SetupRecord, path: str) -> None:
        """Appends a single record to `path`, writing the header first if
        the file does not yet exist.

        Args:
            record: The SetupRecord row to append.
            path: Destination CSV path.
        """

        write_header = not os.path.exists(path) or os.path.getsize(path) == 0

        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(self._row_dict(record))
