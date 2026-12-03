import argparse
import json
from pathlib import Path
import sys

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)



PROJECT_ROOT_FOR_IMPORT = _repo_root()
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from Airformer.core.data_protocol import AirFormerProtocol, STATUS_SUPPORTED
from Airformer.preprocess.build_city_artifacts import build_city_artifacts


def validate_cities(cities, dartboard="50_200", weather_category_mode="constant_available_unknown", timestamp_semantics="local", force_rebuild_cache=False):
    protocol = AirFormerProtocol()
    reports = []
    for city in cities:
        reports.append(
            build_city_artifacts(
                city,
                protocol=protocol,
                dartboard=dartboard,
                weather_category_mode=weather_category_mode,
                timestamp_semantics=timestamp_semantics,
                force_rebuild=force_rebuild_cache,
            )
        )
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", default="\u5b9c\u5bbe,\u4f26\u6566,\u6b66\u6c49,\u5317\u4eac")
    parser.add_argument("--dartboard", default="50_200")
    parser.add_argument("--weather_category_mode", default="constant_available_unknown")
    parser.add_argument("--timestamp_semantics", default="local")
    parser.add_argument("--force_rebuild_cache", action="store_true")
    args = parser.parse_args()
    cities = [city.strip() for city in args.cities.split(",") if city.strip()]
    reports = validate_cities(
        cities,
        dartboard=args.dartboard,
        weather_category_mode=args.weather_category_mode,
        timestamp_semantics=args.timestamp_semantics,
        force_rebuild_cache=args.force_rebuild_cache,
    )
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if any(report["status"] != STATUS_SUPPORTED for report in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
