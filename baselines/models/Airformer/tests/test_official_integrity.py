from Airformer.official_integrity import check_official_integrity, resolve_official_airformer_root


def test_official_integrity_hashes_are_stable():
    root = resolve_official_airformer_root()
    result = check_official_integrity()
    assert (root / "src" / "models" / "airformer.py").exists()
    assert result["modified"] is False
    assert result["python_file_count"] >= 1
