"""Bounded readers for UTF-8 CSV, flat JSON record arrays, and .xlsx."""

import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from feedbacklens.errors import FeedbackLensError
from feedbacklens.ingest.schema import ImportConfig


@dataclass
class SourceTable:
    headers: list[str]
    rows: list[tuple[int, dict[str, Any]]]
    sheet: str | None = None


MAX_COLUMNS = 512


def _headers(values: list[Any]) -> list[str]:
    if not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise FeedbackLensError("Headers must be nonempty strings in the first row.")
    if len(values) != len(set(values)):
        raise FeedbackLensError("Duplicate column headers are not supported.")
    if len(values) > MAX_COLUMNS:
        raise FeedbackLensError(f"Input exceeds the {MAX_COLUMNS} column limit.")
    return list(values)


def _check_rows(table: SourceTable, config: ImportConfig) -> SourceTable:
    if not table.rows:
        raise FeedbackLensError("The input contains no feedback records.")
    if len(table.rows) > config.max_rows:
        raise FeedbackLensError(f"Input exceeds the {config.max_rows} row limit; split the file.")
    return table


def _read_csv(path: Path, config: ImportConfig) -> SourceTable:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        headers = _headers(next(reader, []))
        rows = []
        for number, values in enumerate(reader, start=2):
            # A row reference is a logical CSV record, even if text contains newlines.
            if len(values) != len(headers):
                raise FeedbackLensError(f"CSV record {number}: cell count does not match headers.")
            rows.append((number, dict(zip(headers, values, strict=True))))
            if len(rows) > config.max_rows:
                break
    return _check_rows(SourceTable(headers, rows), config)


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise FeedbackLensError("JSON contains a repeated object key.")
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise FeedbackLensError("JSON NaN and Infinity values are not supported.")


def _read_json(path: Path, config: ImportConfig) -> SourceTable:
    content = json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_json_object,
        parse_constant=_bad_constant,
    )
    if not isinstance(content, list) or not content:
        raise FeedbackLensError("JSON must be a nonempty top-level array of flat objects.")
    if len(content) > config.max_rows:
        raise FeedbackLensError(f"Input exceeds the {config.max_rows} row limit; split the file.")
    headers: dict[str, None] = {}
    for record in content:
        if not isinstance(record, dict):
            raise FeedbackLensError("Each JSON record must be a flat object.")
        for key, value in record.items():
            if isinstance(value, dict | list):
                raise FeedbackLensError("Nested JSON objects and arrays are not supported.")
            if isinstance(value, float) and not math.isfinite(value):
                raise FeedbackLensError("JSON numbers must be finite.")
            headers[key] = None
            if len(headers) > MAX_COLUMNS:
                raise FeedbackLensError(f"Input exceeds the {MAX_COLUMNS} column limit.")
    return _check_rows(
        SourceTable(_headers(list(headers)), list(enumerate(content, start=1))), config
    )


def _read_excel(path: Path, config: ImportConfig) -> SourceTable:
    with ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > config.max_file_bytes * 10:
            raise FeedbackLensError("Excel workbook exceeds the uncompressed size limit.")
    workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        if config.sheet is not None and config.sheet not in workbook.sheetnames:
            raise FeedbackLensError("Requested worksheet does not exist.")
        if not workbook.worksheets:
            raise FeedbackLensError("Excel workbook does not contain a data worksheet.")
        sheet = workbook[config.sheet] if config.sheet else workbook.worksheets[0]
        if sheet not in workbook.worksheets:
            raise FeedbackLensError("Requested sheet is not a data worksheet.")
        if sheet.max_column is None:
            raise FeedbackLensError("Excel worksheet lacks dimensions. Resave or export to CSV.")
        if sheet.max_column > MAX_COLUMNS:
            raise FeedbackLensError(f"Input exceeds the {MAX_COLUMNS} column limit.")
        cells = sheet.iter_rows()
        headers = _headers([cell.value for cell in next(cells, ())])
        rows = []
        for number, row in enumerate(cells, start=2):
            if any(cell.data_type in {"f", "e"} for cell in row):
                raise FeedbackLensError(
                    f"Excel row {number}: formulas and error cells are unsupported; export values."
                )
            values = [cell.value for cell in row]
            if any(
                value is not None and not isinstance(value, str | int | float | date)
                for value in values
            ):
                raise FeedbackLensError(f"Excel row {number}: unsupported cell type.")
            rows.append((number, dict(zip(headers, values, strict=True))))
            if len(rows) > config.max_rows:
                break
        return _check_rows(SourceTable(headers, rows, sheet.title), config)
    finally:
        workbook.close()


def read_table(path: Path, config: ImportConfig) -> SourceTable:
    config.validate()
    try:
        if not path.is_file():
            raise FeedbackLensError("Input file does not exist or is not a regular file.")
        if path.stat().st_size > config.max_file_bytes:
            raise FeedbackLensError(f"Input exceeds the {config.max_file_bytes}-byte file limit.")
        suffix = path.suffix.lower()
        if config.sheet is not None and suffix != ".xlsx":
            raise FeedbackLensError("--sheet applies only to .xlsx files.")
        readers = {".csv": _read_csv, ".json": _read_json, ".xlsx": _read_excel}
        if suffix not in readers:
            raise FeedbackLensError("Supported formats are .csv, .xlsx, and .json (flat array).")
        return readers[suffix](path, config)
    except FeedbackLensError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        csv.Error,
        BadZipFile,
        KeyError,
        IndexError,
        ParseError,
        DefusedXmlException,
        InvalidFileException,
        RecursionError,
    ):
        raise FeedbackLensError(
            "Could not read input. Check UTF-8 encoding, file structure, and access permissions."
        ) from None
