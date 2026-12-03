import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from Airformer.core.data_protocol import AirFormerProtocol


def read_table(path, nrows=None, usecols=None):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        last_error = None
        for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(path, nrows=nrows, usecols=usecols, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise last_error
    return pd.read_excel(path, nrows=nrows, usecols=usecols)


def _optional_dependency_missing(exc):
    text = str(exc).lower()
    return "missing optional dependency" in text or "no module named" in text


def visible_table_files(path):
    suffixes = {".xlsx", ".xls", ".csv"}
    return sorted(
        p for p in Path(path).iterdir()
        if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith("~$")
    )


def table_columns(path):
    return set(read_table(path, nrows=0).columns)


def has_features(path, features):
    try:
        cols = table_columns(path)
    except Exception:
        return False
    return all(feature in cols for feature in features)


def is_data_file(path):
    name = path.name.lower()
    return "timeseries" in name or "data" in name or "\u6570\u636e" in path.name


def is_station_file(path):
    name = path.name.lower()
    if "adj" in name or "matrix" in name or "\u90bb\u63a5" in path.name or "\u77e9\u9635" in path.name:
        return False
    return "station" in name or "site" in name or "\u7ad9\u70b9" in path.name


def _xlsx_shared_strings(zf):
    try:
        data = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(data)
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    return ["".join(t.text or "" for t in si.findall(".//a:t", ns)) for si in root.findall("a:si", ns)]


def _xlsx_cell_text(cell, shared_strings):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(t.text or "" for t in cell.findall(".//" + ns + "t"))
    value = cell.find(ns + "v")
    if value is None or value.text is None:
        return ""
    if cell_type == "s":
        idx = int(value.text)
        return shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
    return value.text


def fast_xlsx_column(path, preferred_columns):
    with zipfile.ZipFile(path) as zf:
        shared_strings = _xlsx_shared_strings(zf)
        sheet = sorted(name for name in zf.namelist() if name.startswith("xl/worksheets/sheet"))[0]
        values = []
        wanted_col = None
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with zf.open(sheet) as stream:
            for _, elem in ET.iterparse(stream, events=("end",)):
                if elem.tag != ns + "row":
                    continue
                row_idx = int(elem.attrib.get("r", "0") or 0)
                cells = list(elem.findall(ns + "c"))
                if row_idx == 1:
                    headers = {}
                    for cell in cells:
                        match = re.match(r"([A-Z]+)", cell.attrib.get("r", ""))
                        if match:
                            headers[match.group(1)] = _xlsx_cell_text(cell, shared_strings).strip()
                    lowered = {key: value.lower() for key, value in headers.items()}
                    for col in preferred_columns:
                        for key, value in headers.items():
                            if value == col or lowered[key] == col.lower():
                                wanted_col = key
                                break
                        if wanted_col:
                            break
                    if wanted_col is None:
                        wanted_col = sorted(headers)[0] if headers else "A"
                else:
                    for cell in cells:
                        match = re.match(r"([A-Z]+)", cell.attrib.get("r", ""))
                        if match and match.group(1) == wanted_col:
                            text = _xlsx_cell_text(cell, shared_strings).strip()
                            if text:
                                values.append(text)
                            break
                elem.clear()
        return values


@lru_cache(maxsize=128)
def station_order_from_data(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        values = fast_xlsx_column(path, ("stationId",))
    else:
        df = read_table(path, usecols=["stationId"])
        values = df["stationId"].astype(str).str.strip().dropna().tolist()
    return tuple(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


@lru_cache(maxsize=128)
def station_ids_from_data(path):
    values = station_order_from_data(path)
    return tuple(sorted(set(values)))


def station_schema_score(path):
    try:
        cols = {str(col).lower() for col in table_columns(path)}
    except Exception:
        return -1
    score = 0
    if any("id" in col or "\u70b9id" in col for col in cols):
        score += 2
    if any("lon" in col or "\u7ecf\u5ea6" in col for col in cols):
        score += 2
    if any("lat" in col or "\u7eac\u5ea6" in col for col in cols):
        score += 2
    return score


def station_ids_from_station_file(path):
    df = read_table(path)
    if df.empty:
        return []
    station_col = "stationId" if "stationId" in df.columns else df.columns[0]
    return df[station_col].astype(str).str.strip().dropna().tolist()


def find_city_files(root, city_name, features):
    city_dir = Path(root) / "data" / city_name
    files = visible_table_files(city_dir)
    data_candidates = [path for path in files if is_data_file(path) and has_features(path, features)]
    station_candidates = [path for path in files if is_station_file(path)]
    if not data_candidates:
        raise FileNotFoundError(f"No feature-complete data file for {city_name}: {city_dir}")
    if not station_candidates:
        raise FileNotFoundError(f"No station metadata file for {city_name}: {city_dir}")
    data_file = data_candidates[0]
    data_ids = set(station_ids_from_data(str(data_file.resolve())))
    scored = []
    for station_file in station_candidates:
        try:
            station_ids = set(station_ids_from_station_file(station_file))
            schema_score = station_schema_score(station_file)
        except ImportError as exc:
            if _optional_dependency_missing(exc):
                scored.append((-1, 0.0, -1, station_file))
                continue
            raise
        match = len(data_ids.intersection(station_ids))
        ratio = match / len(data_ids) if data_ids else 0.0
        scored.append((match, ratio, schema_score, station_file))
    scored.sort(key=lambda item: (item[0], item[1], item[2], str(item[3])), reverse=True)
    best = scored[0]
    if best[1] < 1.0:
        try:
            best_station_ids = set(station_ids_from_station_file(best[3]))
        except ImportError:
            best_station_ids = set()
        missing = sorted(data_ids.difference(best_station_ids))
        raise RuntimeError(
            f"Station metadata mismatch for {city_name}: data_station_count={len(data_ids)}, "
            f"match_count={best[0]}, missing={missing}, data_file={data_file}, "
            f"candidate_scores={[(m, r, str(p)) for m, r, _, p in scored]}"
        )
    return data_file, best[3]


def coordinate_columns(df):
    lon_cols = [col for col in df.columns if "lon" in str(col).lower() or "\u7ecf\u5ea6" in str(col)]
    lat_cols = [col for col in df.columns if "lat" in str(col).lower() or "\u7eac\u5ea6" in str(col)]
    if not lon_cols or not lat_cols:
        raise RuntimeError("Station metadata must contain longitude and latitude columns.")
    return lon_cols[0], lat_cols[0]


def align_station_coordinates(data_file, station_file):
    # Preserve first appearance order from the time-series file without reading
    # the full, feature-wide Excel workbook.
    station_order = list(station_order_from_data(str(Path(data_file).resolve())))
    station_df = read_table(station_file)
    station_col = "stationId" if "stationId" in station_df.columns else station_df.columns[0]
    station_df[station_col] = station_df[station_col].astype(str).str.strip()
    lon_col, lat_col = coordinate_columns(station_df)
    duplicate = station_df[station_df[station_col].duplicated()][station_col].tolist()
    if duplicate:
        raise RuntimeError(f"Duplicate station IDs in metadata: {duplicate}")
    indexed = station_df.set_index(station_col)
    missing = [station for station in station_order if station not in indexed.index]
    if missing:
        raise RuntimeError(f"Missing station coordinates: {missing}")
    coords = indexed.loc[station_order, [lon_col, lat_col]].astype(float).to_numpy(np.float32)
    if not np.isfinite(coords).all():
        raise RuntimeError("Station coordinates contain NaN or Inf.")
    return station_order, coords


def station_order_hash(station_order):
    payload = "\n".join(map(str, station_order)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def coordinate_hash(coords):
    return hashlib.sha256(np.asarray(coords, dtype=np.float32).tobytes()).hexdigest()


def validate_city_station_alignment(city_name, protocol=None):
    protocol = protocol or AirFormerProtocol()
    data_file, station_file = find_city_files(protocol.data_root, city_name, protocol.features)
    station_order, coords = align_station_coordinates(data_file, station_file)
    return {
        "city": city_name,
        "data_file": str(data_file),
        "station_file": str(station_file),
        "num_nodes": len(station_order),
        "station_order": station_order,
        "station_order_hash": station_order_hash(station_order),
        "coordinate_hash": coordinate_hash(coords),
        "coordinates": coords,
    }


def write_alignment_report(city_name, output_dir, protocol=None):
    report = validate_city_station_alignment(city_name, protocol)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "station_coordinates.npy", report.pop("coordinates"))
    (output_dir / "station_order.json").write_text(
        json.dumps(report["station_order"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "validation_report.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "station_order"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
