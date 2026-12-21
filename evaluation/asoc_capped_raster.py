"""Score native 512- and 768-pixel Bag3D renders on identical capped draws."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import svdvals


VIEWS = ('front', 'back')
SIZES = (512, 768)
CAPS = (100, 150, 200)
METRICS = ('lpips', 'fid', 'kid_x100')


def matched_groups(manifest):
    groups = {}
    for row in sorted(manifest['bags'], key=lambda row: (row['category'], row['bag_id'])):
        images = {}
        for view in VIEWS:
            original = row['renders']['Bag3D'][view]
            if not original or not row['reference'][view]:
                break
            archived = Path(original)
            native = archived.with_name(f'{view}_view_768.jpg')
            if not native.is_file():
                break
            for path, size in zip((archived, native), SIZES):
                with Image.open(path) as image:
                    if image.size != (size, size):
                        raise ValueError(f'{path}: {image.size} != {(size, size)}')
            images[view] = [row['reference'][view], str(archived), str(native)]
        if len(images) == len(VIEWS):
            groups.setdefault(row['category'], []).append((row['bag_id'], images))
    return groups


def distribution(generated, reference):
    count, dimension = generated.shape
    centered_gen = (generated - generated.mean(axis=0)) / np.sqrt(count - 1)
    centered_ref = (reference - reference.mean(axis=0)) / np.sqrt(count - 1)
    fid = (np.square(generated.mean(axis=0) - reference.mean(axis=0)).sum()
           + np.square(centered_gen).sum() + np.square(centered_ref).sum()
           - 2 * svdvals(centered_gen @ centered_ref.T).sum())

    def kernel(left, right):
        return (left @ right.T / dimension + 1.0) ** 3

    rng = np.random.default_rng(1234)
    subset = min(count, 50)
    kid = []
    for _ in range(10):
        gen = generated[rng.choice(count, subset, replace=False)]
        ref = reference[rng.choice(count, subset, replace=False)]
        gen_kernel, ref_kernel = kernel(gen, gen), kernel(ref, ref)
        np.fill_diagonal(gen_kernel, 0)
        np.fill_diagonal(ref_kernel, 0)
        kid.append((gen_kernel.sum() + ref_kernel.sum()) / (subset * (subset - 1))
                   - 2 * kernel(gen, ref).mean())
    return max(0, fid), np.mean(kid) * 100


def score(groups, device, workers):
    import torch
    from torch.utils.data import DataLoader
    from torchvision.transforms import Compose, Resize, ToTensor
    from eval import ImagePathDataset, _load_inception, get_activations
    from image_metrics import LPIPS

    inception, device = _load_inception(device)
    perceptual = LPIPS().to(device).eval()
    transform = Compose([Resize((512, 512)), ToTensor()])
    batch_size = 4

    def loader(paths):
        return DataLoader(ImagePathDataset(paths, transforms=transform),
                          batch_size=batch_size, num_workers=workers)

    results = {cap: {view: {size: [] for size in SIZES} for view in VIEWS} for cap in CAPS}
    draws = {cap: {} for cap in CAPS}
    rng = {cap: random.Random(42) for cap in CAPS}
    with torch.inference_mode():
        for category, rows in groups.items():
            print(f'{category}: {len(rows)} paired products', flush=True)
            ids, images = zip(*rows)
            for cap in CAPS:
                draws[cap][category] = {}
            for view in VIEWS:
                refs, *renders = zip(*(row[view] for row in images))
                ref_features = get_activations(refs, inception, batch_size, device, workers)
                gen_features = [get_activations(paths, inception, batch_size, device, workers)
                                for paths in renders]
                lpips = [np.concatenate([
                    perceptual(gen.to(device), ref.to(device)).cpu().numpy().reshape(len(gen), -1).mean(axis=1)
                    for gen, ref in zip(loader(paths), loader(refs))
                ]) for paths in renders]
                indices = range(len(rows))
                for cap in CAPS:
                    picks = [rng[cap].sample(indices, cap) if len(indices) > cap else list(indices)
                             for _ in range(5)]
                    draws[cap][category][view] = [[ids[idx] for idx in draw] for draw in picks]
                    for size, features, distances in zip(SIZES, gen_features, lpips):
                        values = [(distances[draw].mean(), *distribution(features[draw], ref_features[draw]))
                                  for draw in picks]
                        results[cap][view][size].append(np.mean(values, axis=0))

    summary = {}
    for cap, views in results.items():
        summary[cap] = {}
        for size in SIZES:
            summary[cap][size] = {}
            front, back = (np.asarray(views[view][size]) for view in VIEWS)
            for view, values in zip(VIEWS, (front, back)):
                summary[cap][size][view] = dict(zip(METRICS, zip(values.mean(axis=0).tolist(),
                                                               values.std(axis=0).tolist())))
            means = (front.mean(axis=0) + back.mean(axis=0)) / 2
            stds = (front.std(axis=0) + back.std(axis=0)) / 2
            summary[cap][size]['mean'] = dict(zip(METRICS, zip(means.tolist(), stds.tolist())))
    return {'categories': {category: len(rows) for category, rows in groups.items()},
            'metric_input_size': 512, 'runs_per_cap': 5, 'seed': 42,
            'summary': summary, 'sampled_bag_ids': draws}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    groups = matched_groups(json.loads(args.manifest.read_text()))
    if len(groups) != 10 or any(len(rows) < 2 for rows in groups.values()):
        parser.error('Expected at least two matched products in each of ten categories.')
    print({category: len(rows) for category, rows in groups.items()}, flush=True)
    if not args.validate_only:
        report = score(groups, args.device, args.workers)
        args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()