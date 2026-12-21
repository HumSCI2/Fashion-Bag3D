"""Score every shared bag in a frozen manifest, separately by view."""

import argparse
import json
from pathlib import Path


def shared_rows(manifest):
    methods = manifest["methods"]
    rows = [row for row in manifest["bags"] if row["shared"]]
    keys = {(row["category"], row["bag_id"]) for row in rows}
    if len(rows) < 2 or len(keys) != len(rows) or not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected at least two distinct shared bags and unique method names.")
    for row in rows:
        for images in [row["reference"], *(row["renders"][method] for method in methods)]:
            for view in ("front", "back"):
                if not images.get(view) or not Path(images[view]).is_file():
                    raise ValueError(f"Missing shared image: {row['category']}/{row['bag_id']} {view}")
    return rows


def distribution_scores(generated, reference):
    import numpy as np
    from scipy.linalg import svdvals

    # Unbiased polynomial MMD on the full cohort, scaled as in the legacy evaluator.
    def kernel(left, right):
        return (1 + left @ right.T / left.shape[1]) ** 3

    count = len(generated)
    kernel_gen = kernel(generated, generated)
    kernel_ref = kernel(reference, reference)
    kid = 100 * ((kernel_gen.sum() - np.trace(kernel_gen) + kernel_ref.sum() - np.trace(kernel_ref))
                 / (count * (count - 1)) - 2 * kernel(generated, reference).mean())

    # The covariance square-root trace equals the nuclear norm of the cross-factor matrix.
    mean_gen = generated.mean(axis=0)
    mean_ref = reference.mean(axis=0)
    centered_gen = (generated - mean_gen) / np.sqrt(count - 1)
    centered_ref = (reference - mean_ref) / np.sqrt(count - 1)
    fid = (np.square(mean_gen - mean_ref).sum() + np.square(centered_gen).sum()
           + np.square(centered_ref).sum() - 2 * svdvals(centered_gen @ centered_ref.T).sum())
    return {"fid": float(max(0, fid)), "kid_x100": float(kid)}


def score(manifest, rows, args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision.transforms import Compose, Resize, ToTensor
    from eval import CKPT_URL, ImagePathDataset, _load_inception, get_activations
    from image_metrics import LPIPS

    inception, device = _load_inception(args.device)
    perceptual = LPIPS().to(device).eval()
    transform = Compose([Resize((512, 512)), ToTensor()])

    def loader(paths):
        return DataLoader(ImagePathDataset(paths, transforms=transform), batch_size=args.batch_size,
                          num_workers=args.num_workers)

    categories = sorted({row["category"] for row in rows})
    strata = [np.array([idx for idx, row in enumerate(rows) if row["category"] == category])
              for category in categories]
    rng = np.random.default_rng(args.seed)
    bootstrap = np.concatenate([rng.choice(indices, size=(args.bootstrap, len(indices)), replace=True)
                                for indices in strata], axis=1)
    output = {"n_bags": len(rows), "feature_checkpoint": CKPT_URL, "metric_input_size": 512,
              "bootstrap_replicates": args.bootstrap, "seed": args.seed, "views": {}}
    with torch.inference_mode():
        for view in ("front", "back"):
            refs = [row["reference"][view] for row in rows]
            ref_features = get_activations(refs, inception, args.batch_size, device, args.num_workers)
            distances = {}
            table = {}
            for method in manifest["methods"]:
                generated = [row["renders"][method][view] for row in rows]
                features = get_activations(generated, inception, args.batch_size, device, args.num_workers)
                distances[method] = np.concatenate([
                    perceptual(gen.to(device), ref.to(device)).cpu().numpy().reshape(len(gen), -1).mean(axis=1)
                    for gen, ref in zip(loader(generated), loader(refs))
                ])
                table[method] = {"lpips": float(distances[method].mean()),
                                 **distribution_scores(features, ref_features)}
            contrasts = []
            for treatment, control in args.contrast:
                delta = distances[treatment] - distances[control]
                interval = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
                contrasts.append(dict(treatment=treatment, control=control, lpips_delta=float(delta.mean()),
                                      lpips_ci95=interval.tolist()))
            output["views"][view] = {"methods": table, "contrasts": contrasts}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contrast", nargs=2, action="append", default=[], metavar=("TREATMENT", "CONTROL"))
    parser.add_argument("--validate_only", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.bootstrap) < 1 or args.num_workers < 0:
        parser.error("Invalid batch size, worker count, or bootstrap count.")
    manifest = json.loads(args.manifest.read_text())
    rows = shared_rows(manifest)
    for treatment, control in args.contrast:
        if treatment == control or not {treatment, control}.issubset(manifest["methods"]):
            parser.error(f"Invalid contrast: {treatment} vs {control}")
    if args.validate_only:
        print(f"{len(rows)} shared bags across {len(manifest['methods'])} methods")
        return
    results = score(manifest, rows, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()