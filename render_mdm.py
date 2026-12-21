#!/usr/bin/env python3
import os
import json
import glob
import argparse
import hashlib
from subprocess import call
import shutil
import numpy as np
from PIL import Image  # pip install pillow

def _build_four_cardinal_views(camera_azimuth_deg=[0, 90, 180, 270]):
    """Exactly 4 views: yaw = {0°, 90°, 180°, 270°}, pitch = 30°; radius=2, fov=40°."""
    yaws_deg = [x-90 for x in camera_azimuth_deg] #front view
    pitch_deg = 30
    yaws = [np.deg2rad(d) for d in yaws_deg]
    pitchs = [np.deg2rad(pitch_deg)] * 4
    radius = [2.0] * 4
    fov = [np.deg2rad(40.0)] * 4
    return [{'yaw': y, 'pitch': p, 'radius': r, 'fov': f}
            for y, p, r, f in zip(yaws, pitchs, radius, fov)]

def _sha256_of_path(path: str) -> str:
    return hashlib.sha256(path.encode('utf-8')).hexdigest()

def _compose_grid_to_jpg(png_paths, output_jpg_path):
    """
    Save PNGs as a JPG:
      - len==1: save the single image directly
      - len==2: 1x2 grid
      - len==3: 1x3 grid
      - len>=4: 2x2 grid (first 4 images)
    """
    n = len(png_paths)
    if n == 0:
        raise RuntimeError("No images to compose.")

    if n == 1:
        img = Image.open(png_paths[0]).convert("RGB")
        img.save(output_jpg_path, "JPEG", quality=92)
        return

    # Decide grid
    if n == 2:
        rows, cols = 1, 2
        take = 2
    elif n == 3:
        rows, cols = 1, 3
        take = 3
    else:  # n >= 4
        rows, cols = 2, 2
        take = 4

    # Load and normalize size to the first image
    imgs = [Image.open(p).convert("RGB") for p in png_paths[:take]]
    w, h = imgs[0].size
    imgs = [im if im.size == (w, h) else im.resize((w, h), Image.BICUBIC) for im in imgs]

    # Create canvas (white background)
    canvas = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        canvas.paste(im, (c * w, r * h))

    canvas.save(output_jpg_path, "JPEG", quality=92)


def _render_one_glb(glb_path: str, blender_script_path: str, logs_root: str, resolution: int = 512, camera_azimuth_deg: list=[0, 90, 180, 270], render_name: str='render.jpg', blender: str='blender'):
    """Render one GLB using the requested camera angles."""
    glb_dir = os.path.dirname(glb_path)
    folder_id = os.path.basename(glb_dir) or _sha256_of_path(glb_path)
    tmp_out = os.path.join(glb_dir, "_renders_tmp")
    os.makedirs(tmp_out, exist_ok=True)

    views = _build_four_cardinal_views(camera_azimuth_deg)

    args = [
        blender, '-b', '-P', blender_script_path,
        '--',
        '--views', json.dumps(views),
        '--object', os.path.expanduser(glb_path),
        '--resolution', str(resolution),
        '--output_folder', tmp_out,
        '--engine', 'CYCLES',
        '--save_mesh'
    ]

    os.makedirs(logs_root, exist_ok=True)
    log_path = os.path.join(logs_root, f"{folder_id}.log")

    with open(log_path, "w") as lf:
        ret = call(args, stdout=lf, stderr=lf)

    pngs = sorted(glob.glob(os.path.join(tmp_out, "*.png")))
    transforms_json = os.path.join(tmp_out, "transforms.json")

    # modm flatten transparency to white before composing
    for p in pngs:
        flatten_on_white(p)

    if ret != 0 or len(pngs) == 0:
        with open(os.path.join(logs_root, f"{folder_id}.failed"), "w") as ff:
            ff.write(f"Return code: {ret}\nArgs: {args}\n")
        return False

    out_jpg = os.path.join(glb_dir, render_name)
    try:
        _compose_grid_to_jpg(pngs[:4], out_jpg)
    except Exception as e:
        with open(os.path.join(logs_root, f"{folder_id}.failed"), "w") as ff:
            ff.write(f"Compose error: {repr(e)}\n")
        return False
    finally:
        for p in pngs:
            try: os.remove(p)
            except: pass
        try:
            if os.path.exists(transforms_json):
                os.remove(transforms_json)
            if os.path.isdir(tmp_out) and not os.listdir(tmp_out):
                os.rmdir(tmp_out)
        except Exception:
            pass

    return True

def _find_single_glb_folders(root_dir: str):
    """Yield (folder_path, glb_path) for each folder containing exactly one .glb."""
    for dirpath, _, filenames in os.walk(root_dir):
        glbs = [f for f in filenames if f.lower().endswith(".glb")]
        if len(glbs) == 1:
            yield dirpath, os.path.join(dirpath, glbs[0])

def flatten_on_white(path_in):
    """Flatten transparent background (alpha) to white, in place."""
    im = Image.open(path_in)
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        im.save(path_in, "PNG", quality=95)


def _normalize_glb_layout(root_dir: str):
    """
    For any directory under root_dir that contains multiple .glb files,
    create a new subfolder for each glb (named after the glb stem) and
    move the glb into that subfolder.

    After this, each folder will have at most one .glb, so
    _find_single_glb_folders can work normally.
    """
    for dirpath, _, filenames in os.walk(root_dir):
        glbs = [f for f in filenames if f.lower().endswith(".glb") and  "unwarp" not in f.lower() ]
        if len(glbs) <= 1:
            # 0 or 1 glb: nothing to fix here
            continue

        print(f"[normalize] {dirpath} has {len(glbs)} glb files; splitting into subfolders...")

        for glb_name in glbs:
            stem = os.path.splitext(glb_name)[0]
            src = os.path.join(dirpath, glb_name)

            # new subfolder named after the glb (without extension)
            dst_dir = os.path.join(dirpath, stem)
            os.makedirs(dst_dir, exist_ok=True)

            dst = os.path.join(dst_dir, glb_name)

            # avoid moving if already in place
            if os.path.abspath(src) == os.path.abspath(dst):
                continue

            print(f"  - moving {src} -> {dst}")
            shutil.move(src, dst)


def main():
    parser = argparse.ArgumentParser(description="Render GLB files from per-bag folders.")
    parser.add_argument("--root_dir", nargs="+", required=True, help="One or more roots containing per-bag GLB folders.")
    parser.add_argument("--blender", default="blender", help="Blender executable or its absolute path.")
    parser.add_argument("--resolution", type=int, default=512, help="Render resolution (square).")
    ## render params
    # camera_azimuth_deg [180], back_view.jpg 
    # camera_azimuth_deg [0], front_view.jpg
    # camera_azimuth_deg [0, 90, 180, 270], render.jpg
    parser.add_argument("--camera_azimuth_deg", type=float, nargs="+", default=[180], help="One to four render angles in degrees.")
    parser.add_argument("--render_name", type=str, default='back_view.jpg', help="The name of the rendered images")
    parser.add_argument("--max_folders", type=int, default=None, help="Optional limit for testing.")
    parser.add_argument("--blender_script", default=None, help="Path to blender_script/render.py (auto-detect if omitted).")
    args = parser.parse_args()

    blender = shutil.which(args.blender)
    if blender is None:
        parser.error(f"Blender executable not found: {args.blender}")
    if len(args.camera_azimuth_deg) > 4:
        parser.error("Provide at most four camera angles.")
    for root_dir in args.root_dir:
        if not os.path.isdir(root_dir):
            parser.error(f"Mesh folder does not exist: {root_dir}")

    if args.blender_script is None:
        script_path = os.path.join(os.path.dirname(__file__), "blender_script", "render.py")
    else:
        script_path = args.blender_script
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Blender script missing: {script_path}")
    

    for root_dir in args.root_dir:

        logs_root = os.path.join(root_dir, "logs")
        count = 0
        successes = 0

        for folder, glb in _find_single_glb_folders(root_dir):
            if args.max_folders is not None and count >= args.max_folders:
                break
            count += 1
            print(f"[{count}] Rendering: {glb}")
            ok = _render_one_glb(glb, script_path, logs_root, resolution=args.resolution, camera_azimuth_deg=args.camera_azimuth_deg, render_name=args.render_name, blender=blender)
            if ok:
                successes += 1
                print(f"  -> OK: {os.path.join(folder, args.render_name)}")
            else:
                print(f"  -> FAILED. See logs in: {logs_root}")

        print(f"Done. {successes}/{count} folders rendered.")

    print("all done!")
if __name__ == "__main__":
    main()
