"""Inventory reference and render pairs without loading inference models."""

import argparse
from collections import Counter
import json
from pathlib import Path


VIEWS = ("front", "back")
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def image_path(path):
    return str(path.resolve()) if path.is_file() and path.stat().st_size else None


def references(folder):
    try:
        labels = json.loads((folder / "labels.json").read_text())
        if not isinstance(labels, dict):
            raise ValueError("expected an object")
    except (OSError, ValueError):
        return dict.fromkeys(VIEWS), "missing_or_invalid_labels"
    paths = {}
    for view in VIEWS:
        name = labels.get(f"{view}_view")
        paths[view] = image_path(folder / name) if isinstance(name, str) and name else None
    if not all(paths.values()):
        return paths, "missing_reference_view"
    if paths["front"] == paths["back"]:
        return paths, "duplicate_reference_view"
    return paths, None


def renders(folder):
    files = sorted(folder.iterdir()) if folder.is_dir() else []
    paths = {}
    for view in VIEWS:
        candidates = [file for file in files if file.stem.lower() == f"{view}_view"
                      and file.suffix.lower() in EXTENSIONS]
        paths[view] = image_path(candidates[0]) if len(candidates) == 1 else None
    return paths


def audit(ref_root, method_roots, annotation_root, categories):
    rows = []
    summary = {}
    for category in categories:
        counts = Counter()
        for folder in sorted((ref_root / category).iterdir()):
            if not folder.is_dir():
                continue
            reference, reason = references(folder)
            annotation = annotation_root / category / f"{folder.name}.json" if annotation_root else None
            methods = {method: renders(root / category / subdir / folder.name)
                       for method, (root, subdir) in method_roots.items()}
            counts["product_folders"] += 1
            counts[reason or "reference_pairs"] += 1
            for method, paths in methods.items():
                counts[f"{method}_render_pairs"] += int(all(paths.values()))
                counts[f"{method}_matched_pairs"] += int(reason is None and all(paths.values()))
            shared = reason is None and all(all(paths.values()) for paths in methods.values())
            counts["shared_pairs"] += int(shared)
            annotation_path = str(annotation.resolve()) if annotation and annotation.is_file() else None
            counts["annotation_files"] += int(annotation_path is not None)
            rows.append(dict(category=category, bag_id=folder.name, reference=reference,
                             reference_issue=reason, annotation=annotation_path,
                             renders=methods, shared=shared))
        summary[category] = dict(counts)
    return {"schema_version": 1, "methods": list(method_roots), "summary": summary, "bags": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--method", nargs=3, action="append", required=True,
                        metavar=("NAME", "ROOT", "CATEGORY_SUBDIR"), help="Use . for no category subdirectory.")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = {name: (Path(root), subdir) for name, root, subdir in args.method}
    if len(roots) != len(args.method):
        parser.error("Method names must be unique.")
    for root in [args.references, *(root for root, _ in roots.values())]:
        if not root.is_dir():
            parser.error(f"Missing directory: {root}")
    categories = sorted(set(args.categories or [path.name for path in args.references.iterdir() if path.is_dir()]))
    for category in categories:
        if not (args.references / category).is_dir():
            parser.error(f"Missing reference category: {category}")
    manifest = audit(args.references, roots, args.annotations, categories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()