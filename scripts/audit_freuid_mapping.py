from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import load_paths_config, resolve_path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
ID_LIKE_PATTERNS = ("id", "image", "path", "file", "filename", "document", "sample", "public_test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit FREUID sample_submission ID to image-file mapping.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = load_paths_config()
    data_dir = resolve_path(args.data_dir) if args.data_dir else paths["extracted_data_dir"]
    audit = run_audit(data_dir, sample_size=args.sample_size, seed=args.seed)
    write_reports(audit)
    print_conclusion(audit)


def run_audit(data_dir: Path, sample_size: int, seed: int) -> dict[str, Any]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    all_files = [path for path in data_dir.rglob("*") if path.is_file()]
    csv_paths = sorted([path for path in all_files if path.suffix.lower() == ".csv"])
    image_paths = sorted([path for path in all_files if path.suffix.lower() in IMAGE_EXTENSIONS])
    sample_path = data_dir / "sample_submission.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"sample_submission.csv not found: {sample_path}")
    sample = pd.read_csv(sample_path)
    sample_ids = sample["id"].astype(str).tolist()
    sample_id_set = set(sample_ids)

    image_inventory = build_image_inventory(data_dir, image_paths)
    csv_summaries = inspect_csvs(csv_paths)
    image_indices = build_image_indices(data_dir, image_paths)
    match_report, mapping_rows = match_sample_ids(sample_ids, image_indices)
    csv_search_report = search_sample_ids(seed_sample(sample_ids, sample_size, seed), csv_paths, image_paths)
    public_test_report = inspect_public_test_usage(data_dir, image_paths, image_indices, sample_id_set, csv_summaries)

    audit = {
        "data_dir": str(data_dir),
        "total_files": len(all_files),
        "csv_files": [str(path.relative_to(data_dir)) for path in csv_paths],
        "image_inventory": image_inventory,
        "csv_summaries": csv_summaries,
        "sample_submission": {
            "path": str(sample_path.relative_to(data_dir)),
            "rows": int(len(sample)),
            "columns": list(sample.columns),
            "duplicate_ids": int(sample["id"].duplicated().sum()),
        },
        "matching": match_report,
        "csv_and_path_search_for_random_sample_ids": csv_search_report,
        "public_test_usage": public_test_report,
        "conclusion": build_conclusion(match_report, public_test_report, csv_summaries),
    }
    write_mapping_candidates(mapping_rows)
    return audit


def build_image_inventory(data_dir: Path, image_paths: list[Path]) -> dict[str, Any]:
    by_folder: dict[str, dict[str, Any]] = {}
    folder_counter = Counter(str(path.parent.relative_to(data_dir)) for path in image_paths)
    for folder, count in sorted(folder_counter.items()):
        folder_paths = [path for path in image_paths if str(path.parent.relative_to(data_dir)) == folder]
        by_folder[folder] = {
            "image_count": count,
            "extension_counts": dict(Counter(path.suffix.lower() for path in folder_paths)),
            "first_20_paths": [str(path.relative_to(data_dir)) for path in folder_paths[:20]],
        }
    return {
        "total_images": len(image_paths),
        "image_count_by_folder": by_folder,
        "test_like_folders": [folder for folder in by_folder if any(token in folder.lower() for token in ["test", "public"])],
        "train_like_folders": [folder for folder in by_folder if "train" in folder.lower()],
    }


def inspect_csvs(csv_paths: list[Path]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for path in csv_paths:
        try:
            frame = pd.read_csv(path)
            id_like_columns = [col for col in frame.columns if any(pattern in col.lower() for pattern in ID_LIKE_PATTERNS)]
            duplicates = {
                col: int(frame[col].astype(str).duplicated().sum())
                for col in id_like_columns
            }
            summaries[str(path)] = {
                "relative_path": str(path),
                "shape": [int(frame.shape[0]), int(frame.shape[1])],
                "columns": list(frame.columns),
                "id_like_columns": id_like_columns,
                "first_5_rows": frame.head(5).fillna("").astype(str).to_dict(orient="records"),
                "missing_values": {col: int(value) for col, value in frame.isna().sum().to_dict().items()},
                "duplicate_counts_by_id_like_column": duplicates,
            }
        except Exception as exc:
            summaries[str(path)] = {"error": str(exc)}
    return summaries


def build_image_indices(data_dir: Path, image_paths: list[Path]) -> dict[str, Any]:
    exact: dict[str, list[Path]] = defaultdict(list)
    lower: dict[str, list[Path]] = defaultdict(list)
    normalized: dict[str, list[Path]] = defaultdict(list)
    for path in image_paths:
        stem = path.stem
        exact[stem].append(path)
        lower[stem.lower()].append(path)
        normalized[normalize_id(stem)].append(path)
    return {
        "paths": image_paths,
        "exact": exact,
        "lower": lower,
        "normalized": normalized,
        "stems": [path.stem for path in image_paths],
        "relative_paths": {path: str(path.relative_to(data_dir)) for path in image_paths},
    }


def match_sample_ids(sample_ids: list[str], image_indices: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    exact = image_indices["exact"]
    lower = image_indices["lower"]
    normalized = image_indices["normalized"]
    stems = image_indices["stems"]
    paths = image_indices["paths"]
    rel = image_indices["relative_paths"]
    stem_set = set(stems)
    sample_set = set(sample_ids)

    exact_matches = {sid: exact[sid][0] for sid in sample_ids if sid in exact}
    lower_matches = {sid: lower[sid.lower()][0] for sid in sample_ids if sid.lower() in lower}
    norm_matches = {sid: normalized[normalize_id(sid)][0] for sid in sample_ids if normalize_id(sid) in normalized}
    substring_matches = first_substring_matches(sample_ids, paths)
    stem_in_sample_matches = first_stem_in_sample_matches(sample_ids, paths)
    prefix_counts = {size: prefix_match_count(sample_ids, stems, size) for size in [8, 12, 16, 24, 32]}
    suffix_counts = {size: suffix_match_count(sample_ids, stems, size) for size in [8, 12, 16, 24, 32]}
    prefix16_to_path = first_prefix_path_index(paths, 16)
    repeated_stems = {stem: count for stem, count in Counter(stems).items() if count > 1}
    repeated_sample_ids = {sid: count for sid, count in Counter(sample_ids).items() if count > 1}

    rows = []
    for sid in sample_ids:
        exact_path = exact_matches.get(sid)
        lower_path = lower_matches.get(sid)
        norm_path = norm_matches.get(sid)
        sub_path = substring_matches.get(sid)
        prefix_path = prefix16_to_path.get(sid[:16]) if len(sid) >= 16 else None
        final_path, match_type = choose_match(exact_path, lower_path, norm_path, sub_path, prefix_path)
        rows.append(
            {
                "sample_id": sid,
                "exact_match_path": rel.get(exact_path, "") if exact_path else "",
                "lowercase_match_path": rel.get(lower_path, "") if lower_path else "",
                "normalized_match_path": rel.get(norm_path, "") if norm_path else "",
                "substring_match_path": rel.get(sub_path, "") if sub_path else "",
                "prefix_match_path": rel.get(prefix_path, "") if prefix_path else "",
                "final_best_match_path": rel.get(final_path, "") if final_path else "",
                "match_type": match_type,
            }
        )

    unmatched_public_stems = [stem for stem in stems if stem not in sample_set]
    report = {
        "sample_rows": len(sample_ids),
        "unique_sample_ids": len(sample_set),
        "total_image_files_considered": len(paths),
        "unique_image_stems": len(stem_set),
        "exact_stem_match_count": len(exact_matches),
        "lowercase_exact_stem_match_count": len(lower_matches),
        "normalized_match_count": len(norm_matches),
        "sample_id_is_substring_of_filename_count": len(substring_matches),
        "filename_stem_is_substring_of_sample_id_count": len(stem_in_sample_matches),
        "prefix_match_counts": prefix_counts,
        "suffix_match_counts": suffix_counts,
        "repeated_sample_ids": repeated_sample_ids,
        "repeated_image_stems_count": len(repeated_stems),
        "repeated_image_stems_examples": dict(list(repeated_stems.items())[:20]),
        "matched_id_examples": list(exact_matches.keys())[:20],
        "missing_id_examples": [sid for sid in sample_ids if sid not in exact_matches][:20],
        "unmatched_image_stem_examples": unmatched_public_stems[:20],
    }
    return report, rows


def first_substring_matches(sample_ids: list[str], image_paths: list[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    sample_set = set(sample_ids)
    id_lengths = sorted({len(sid) for sid in sample_ids if len(sid) >= 8})
    for path in image_paths:
        filename = path.name
        for length in id_lengths:
            if len(filename) < length:
                continue
            for start in range(0, len(filename) - length + 1):
                candidate = filename[start : start + length]
                if candidate in sample_set and candidate not in result:
                    result[candidate] = path
    return result


def first_stem_in_sample_matches(sample_ids: list[str], image_paths: list[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    sample_set = set(sample_ids)
    for path in image_paths:
        stem = path.stem
        if stem in sample_set:
            result[stem] = path
    return result


def first_prefix_path_index(image_paths: list[Path], size: int) -> dict[str, Path]:
    result = {}
    for path in image_paths:
        stem = path.stem
        if len(stem) >= size and stem[:size] not in result:
            result[stem[:size]] = path
    return result


def prefix_match_count(sample_ids: list[str], stems: list[str], size: int) -> int:
    prefixes = {stem[:size] for stem in stems if len(stem) >= size}
    return sum(1 for sid in sample_ids if len(sid) >= size and sid[:size] in prefixes)


def suffix_match_count(sample_ids: list[str], stems: list[str], size: int) -> int:
    suffixes = {stem[-size:] for stem in stems if len(stem) >= size}
    return sum(1 for sid in sample_ids if len(sid) >= size and sid[-size:] in suffixes)


def choose_match(*paths: Path | None) -> tuple[Path | None, str]:
    names = ["exact", "lowercase", "normalized", "substring", "prefix"]
    for name, path in zip(names, paths, strict=True):
        if path is not None:
            return path, name
    return None, "missing"


def search_sample_ids(sample_ids: list[str], csv_paths: list[Path], image_paths: list[Path]) -> dict[str, Any]:
    image_path_strings = [str(path) for path in image_paths]
    csv_frames = {}
    for path in csv_paths:
        try:
            csv_frames[path] = pd.read_csv(path, dtype=str).fillna("")
        except Exception:
            pass

    results = {}
    train_labels_key = next((path for path in csv_frames if path.name == "train_labels.csv"), None)
    train_sample_key = next((path for path in csv_frames if path.name == "train_sample_labels.csv"), None)
    for sid in sample_ids:
        csv_hits = []
        for path, frame in csv_frames.items():
            mask = frame.apply(lambda col: col.astype(str).str.contains(sid, regex=False, na=False)).any(axis=1)
            if mask.any():
                csv_hits.append({"csv": str(path), "rows": int(mask.sum())})
        results[sid] = {
            "in_any_csv_cell": csv_hits,
            "in_any_image_filename_or_path": [path for path in image_path_strings if sid in path][:5],
            "in_train_labels_csv": bool(train_labels_key and any(hit["csv"] == str(train_labels_key) for hit in csv_hits)),
            "in_train_sample_labels_csv": bool(train_sample_key and any(hit["csv"] == str(train_sample_key) for hit in csv_hits)),
        }
    return results


def inspect_public_test_usage(
    data_dir: Path,
    image_paths: list[Path],
    image_indices: dict[str, Any],
    sample_id_set: set[str],
    csv_summaries: dict[str, Any],
) -> dict[str, Any]:
    public_test_images = [path for path in image_paths if "public_test" in path.relative_to(data_dir).parts]
    public_stems = {path.stem for path in public_test_images}
    matched = public_stems & sample_id_set
    unmatched = public_stems - sample_id_set
    train_ids, train_image_stems = load_train_id_sets(data_dir)
    nested_parts = Counter(tuple(path.relative_to(data_dir).parts[:2]) for path in public_test_images)
    return {
        "total_public_test_images": len(public_test_images),
        "matched_to_sample_submission_ids": len(matched),
        "unmatched_public_test_images": len(unmatched),
        "unmatched_stems_look_like_train_ids": len(unmatched & train_ids),
        "unmatched_stems_appear_in_train_image_path_stems": len(unmatched & train_image_stems),
        "nested_folder_counts_first_two_parts": {"/".join(key): value for key, value in nested_parts.items()},
        "unmatched_public_test_stem_examples": sorted(unmatched)[:20],
    }


def load_train_id_sets(data_dir: Path) -> tuple[set[str], set[str]]:
    train_path = data_dir / "train_labels.csv"
    if not train_path.exists():
        return set(), set()
    frame = pd.read_csv(train_path, dtype=str).fillna("")
    train_ids = set(frame["id"].astype(str)) if "id" in frame.columns else set()
    image_stems = {Path(value).stem for value in frame["image_path"].astype(str)} if "image_path" in frame.columns else set()
    return train_ids, image_stems


def write_mapping_candidates(rows: list[dict[str, str]]) -> None:
    output = Path("outputs/reports/sample_id_to_image_mapping_candidates.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def write_reports(audit: dict[str, Any]) -> None:
    output_dir = Path("outputs/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "freuid_mapping_audit.json"
    txt_path = output_dir / "freuid_mapping_audit.txt"
    json_path.write_text(json.dumps(to_jsonable(audit), indent=2), encoding="utf-8")
    txt_path.write_text(render_text_report(audit), encoding="utf-8")
    print(f"Wrote JSON report: {json_path}")
    print(f"Wrote text report: {txt_path}")
    print("Wrote mapping candidates: outputs/reports/sample_id_to_image_mapping_candidates.csv")


def render_text_report(audit: dict[str, Any]) -> str:
    lines = []
    lines.append("FREUID Mapping Audit")
    lines.append("====================")
    lines.append(f"Data dir: {audit['data_dir']}")
    lines.append(f"Total files: {audit['total_files']:,}")
    lines.append("")
    lines.append("CSV files:")
    lines.extend(f"- {path}" for path in audit["csv_files"])
    lines.append("")
    lines.append("Image folders:")
    for folder, info in audit["image_inventory"]["image_count_by_folder"].items():
        lines.append(f"- {folder}: {info['image_count']:,} images {info['extension_counts']}")
        for example in info["first_20_paths"]:
            lines.append(f"  {example}")
    lines.append("")
    lines.append("CSV summaries:")
    for summary in audit["csv_summaries"].values():
        lines.append(f"- {summary.get('relative_path', summary.get('path', 'csv'))}")
        lines.append(f"  shape: {summary.get('shape')}")
        lines.append(f"  columns: {summary.get('columns')}")
        lines.append(f"  id-like columns: {summary.get('id_like_columns')}")
        lines.append(f"  duplicates: {summary.get('duplicate_counts_by_id_like_column')}")
        lines.append(f"  missing: {summary.get('missing_values')}")
        lines.append(f"  first 5 rows: {summary.get('first_5_rows')}")
    lines.append("")
    lines.append("Matching:")
    for key, value in audit["matching"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("Public test usage:")
    for key, value in audit["public_test_usage"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("Conclusion:")
    for item in audit["conclusion"]:
        lines.append(f"- {item}")
    return "\n".join(lines)


def print_conclusion(audit: dict[str, Any]) -> None:
    print()
    print("Conclusion")
    print("==========")
    for item in audit["conclusion"]:
        print(f"- {item}")


def build_conclusion(match_report: dict[str, Any], public_test_report: dict[str, Any], csv_summaries: dict[str, Any]) -> list[str]:
    exact = match_report["exact_stem_match_count"]
    sample_rows = match_report["sample_rows"]
    total_public = public_test_report["total_public_test_images"]
    unmatched_public = public_test_report["unmatched_public_test_images"]
    conclusions = [
        f"Current exact stem mapping predicts {exact:,} of {sample_rows:,} submission rows ({exact / max(1, sample_rows):.2%}).",
        "Rows with exact matches are currently mapped to image stems correctly if sample_submission id equals file stem.",
        f"Only {exact:,} rows are predicted because the local public_test image folder contains {total_public:,} images, not 142,818 images.",
        f"There are {unmatched_public:,} public_test image stems not matching sample_submission ids.",
    ]
    if match_report["normalized_match_count"] > exact:
        conclusions.append("Normalized matching finds additional candidates; prediction path should be updated to use normalized matching.")
    else:
        conclusions.append("Lowercase/normalized matching does not materially increase coverage over exact stem matching.")
    conclusions.append("No obvious mapping CSV is present among extracted CSVs unless a CSV summary shows an extra id/path column outside sample/train labels.")
    conclusions.append("Next code change should depend on this report: if prefix/substring matches are high, update resolver; otherwise inspect raw zip/download for missing test images or a separate mapping file.")
    return conclusions


def normalize_id(value: str) -> str:
    return value.lower().replace("-", "").replace("_", "")


def seed_sample(values: list[str], sample_size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    if len(values) <= sample_size:
        return list(values)
    return rng.sample(values, sample_size)


def to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


if __name__ == "__main__":
    main()
