import json
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mvadapter.pipelines.pipeline_texture import ModProcessConfig, TexturePipeline


def complete_glb(path):
    if not path.is_file() or path.stat().st_size <= 12:
        return False
    with path.open("rb") as stream:
        return stream.read(12) == struct.pack("<4sII", b"glTF", 2, path.stat().st_size)


def main(run):
    labels = json.loads((run / "labels.json").read_text())
    pending = []
    for method in ("Bag3D", "FrontOnly"):
        for asset in sorted(labels):
            folder = run / method / "textured" / asset
            name = f"{asset}_i2tex"
            dest = folder / f"{name}_shaded.glb"
            if not complete_glb(dest):
                pending.append((method, asset, name, dest))

    print(f"Missing textured meshes: {len(pending)}", flush=True)
    if not pending:
        return

    pipeline = TexturePipeline("./checkpoints/RealESRGAN_x2plus.pth", "./checkpoints/big-lama.pt", "cuda:0")
    failures = []
    for method, asset, name, dest in pending:
        print(f"[retry] {method}/{asset}", flush=True)
        try:
            raw = run / method / "geometry" / f"{asset}.glb"
            grid = dest.parent / f"{name}.png"
            if not complete_glb(raw) or not grid.is_file():
                raise FileNotFoundError(f"Missing saved geometry or view grid: {raw}, {grid}")
            with TemporaryDirectory(dir=dest.parent) as temp:
                mesh = Path(temp) / raw.name
                mesh.symlink_to(raw.resolve())
                result = pipeline(
                    mesh_path=str(mesh),
                    save_dir=temp,
                    save_name=name,
                    uv_unwarp=True,
                    uv_size=4096,
                    rgb_path=str(grid),
                    rgb_process_config=ModProcessConfig(view_upscale=True, inpaint_mode="view"),
                    camera_azimuth_deg=[-90, 0, 90, 180, 90, 90],
                )
                if not result.shaded_model_save_path or not complete_glb(Path(result.shaded_model_save_path)):
                    raise ValueError("Texture pipeline did not export a complete GLB")
                Path(result.shaded_model_save_path).replace(dest)
            print(f"[done] {dest}", flush=True)
        except Exception as error:
            print(f"[error] {method}/{asset}: {error}", flush=True)
            failures.append(f"{method}/{asset}")
    if failures:
        sys.exit("Texture retries failed: " + ", ".join(failures))


if __name__ == "__main__":
    main(Path(sys.argv[1]))