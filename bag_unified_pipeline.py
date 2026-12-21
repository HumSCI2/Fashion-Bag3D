#!/usr/bin/env python3
import os
import glob
import json
import argparse
from PIL import Image


# ----------------------
# Shared helpers
# ----------------------
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")

##modm
## find front_view.jpg or back_view.jpg given a folder, from its lable.json
def find_view_image_from_json(folder: str, view_stem: str):
    """
    Read labels.json under the given folder and return the full path
    of the front or back view image (as specified by view_stem = 'front' or 'back').

    Returns:
        str | None: full image path if found and file exists, else None.
    """
    label_path = os.path.join(folder, "labels.json")
    if not os.path.isfile(label_path):
        return None

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            labels = json.load(f)
    except Exception:
        return None

    img_name = labels.get(view_stem)
    if not img_name:
        return None

    img_path = os.path.join(folder, img_name)
    if os.path.isfile(img_path):
        return img_path

    # fallback: match by name ignoring extension
    stem_lower = os.path.splitext(img_name)[0].lower()
    for f in os.listdir(folder):
        if f.lower().endswith(VALID_EXTS) and os.path.splitext(f)[0].lower() == stem_lower:
            return os.path.join(folder, f)

    return None

##modm
### find front_view.jpg or back_view.jpg given a folder
def find_view_image(folder: str, view_stem: str):
    """Return first path in folder that matches <view_stem>.<ext> or contains the keyword."""
    for ext in VALID_EXTS:
        path = os.path.join(folder, f"{view_stem}{ext}")
        if os.path.isfile(path):
            return path
    # fallback: filename contains the keyword
    view_lower = view_stem.lower()
    cands = []
    for f in os.listdir(folder):
        if f.lower().endswith(VALID_EXTS) and view_lower in os.path.splitext(f)[0].lower():
            cands.append(os.path.join(folder, f))
    cands.sort()
    return cands[0] if cands else None


def load_front_back_images(folder: str):
    """Load front_view (required) and back_view (optional) images from folder."""
    front_path = find_view_image_from_json(folder, "front_view")
    if not front_path:
        return None, None
    back_path = find_view_image_from_json(folder, "back_view")
    imgs = [Image.open(front_path).convert("RGB")]
    if back_path:
        imgs.append(Image.open(back_path).convert("RGB"))
    return imgs, front_path


def read_back_view_text(json_path):
    """Read 'back view' description text from JSON output."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in ["back view", "Back view", "Back View", "back", "Back"]:
            val = data.get(k, "")
            if isinstance(val, str) and val.strip():
                return val.strip()
        fb = data.get("selected", {}).get("back", {})
        if isinstance(fb, dict):
            notes = fb.get("notes", "")
            if isinstance(notes, str) and notes.strip():
                return notes.strip()
        return ""
    except Exception:
        return ""


def find_mesh_path(glb_root, bag_name):
    """Expect Trellis GLB saved as <glb_root>/<bag_name>.glb"""
    cand = os.path.join(glb_root, f"{bag_name}.glb")
    return cand if os.path.exists(cand) else None


# ----------------------
# Main
# ----------------------
def experiment_inputs(bag_dir, json_root, geometry, prompt):
    front = find_view_image_from_json(bag_dir, "front_view")
    back = find_view_image_from_json(bag_dir, "back_view") if geometry != "front" else None
    if not front or (geometry == "dual" and (not back or os.path.samefile(front, back))):
        raise ValueError("Missing required distinct input view(s)")
    annotation = os.path.join(json_root, f"{os.path.basename(bag_dir)}.json")
    if prompt == "none":
        return front, back, ""
    if not os.path.isfile(annotation):
        raise ValueError("Missing annotation file")
    description = read_back_view_text(annotation)
    if prompt == "annotated" and not description:
        raise ValueError("Missing back-view description")
    return front, back, description or "plain back panel, minimal details"


def main():
    parser = argparse.ArgumentParser(
        description="Unified Trellis -> MV-Adapter pipeline"
    )
    # I/O
    parser.add_argument("--ref_images_root", type=str,
                        help="Per-bag folders containing front_view/back_view images.")
    parser.add_argument("--json_root", type=str,
                        help="Folder containing <bag_name>.json annotations.")
    parser.add_argument("--check_inputs", action="store_true",
                        help="Decode selected images and validate prompts without loading models.")
    parser.add_argument("--trellis_glb_root", type=str,
                        default="outputs/trellis",
                        help="Where Trellis will output <bag_name>.glb.")
    parser.add_argument("--mv_save_root", type=str,
                        default="outputs/bag3d",
                        help="MV-Adapter output root per bag.")

    # Trellis params
    parser.add_argument("--trellis_seed", type=int, default=1)
    parser.add_argument("--sparse_steps", type=int, default=12)
    parser.add_argument("--sparse_cfg", type=float, default=7.5)
    parser.add_argument("--slat_steps", type=int, default=12)
    parser.add_argument("--slat_cfg", type=float, default=3.0)
    parser.add_argument("--trellis_preview", action="store_true", default=False)

    # MV-Adapter params
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--variant", default="sdxl", choices=["sdxl"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference_conditioning_scale", type=float, default=1.0)
    parser.add_argument("--preprocess_mesh", action="store_true", default=False)
    parser.add_argument("--remove_bg", action=argparse.BooleanOptionalAction, default=True)

    # Flow control
    parser.add_argument("--skip_trellis_if_glb_exists", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse an existing TRELLIS mesh and continue to texturing.")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N bags for debugging.")
    parser.add_argument("--geometry", choices=["auto", "front", "dual"], default="auto")
    parser.add_argument("--prompt", choices=["auto", "none", "annotated"], default="auto")
    parser.add_argument("--bag_ids", nargs="+")
    parser.add_argument("--view_size", type=int, default=512)
    parser.add_argument("--uv_size", type=int, default=4096)
    parser.add_argument("--mv_steps", type=int, default=50)
    parser.add_argument("--mv_guidance", type=float, default=3)

    args = parser.parse_args()
    if args.ref_images_root is None and args.json_root is None:
        sample = os.path.join(os.path.dirname(__file__), "sample")
        args.ref_images_root = os.path.join(sample, "images")
        args.json_root = os.path.join(sample, "annotations")
        if args.geometry == "auto":
            args.geometry = "dual"
        if args.prompt == "auto":
            args.prompt = "annotated"
    elif not args.ref_images_root or not args.json_root:
        parser.error("Supply both --ref_images_root and --json_root for custom inputs.")
    for path in (args.ref_images_root, args.json_root):
        if not os.path.isdir(path):
            parser.error(f"Input folder does not exist: {path}")
    if min(args.view_size, args.uv_size, args.mv_steps) < 1 or args.view_size % 8:
        parser.error("Sizes and steps must be positive; view size must be divisible by 8.")
    bag_folders = sorted(path for path in glob.glob(os.path.join(args.ref_images_root, "*"))
                         if os.path.isdir(path))
    if args.bag_ids:
        folders = {os.path.basename(path): path for path in bag_folders}
        unknown = sorted(set(args.bag_ids) - folders.keys())
        if unknown:
            parser.error(f"Unknown bag IDs: {', '.join(unknown)}")
        bag_folders = [folders[bag_id] for bag_id in dict.fromkeys(args.bag_ids)]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("Limit must be positive.")
        bag_folders = bag_folders[:args.limit]
    if not bag_folders:
        parser.error("No input bag folders selected.")
    if args.check_inputs:
        for folder in bag_folders:
            try:
                front, back, description = experiment_inputs(folder, args.json_root, args.geometry, args.prompt)
                for path in (front, back):
                    if path:
                        with Image.open(path) as image:
                            image.load()
            except (ValueError, OSError) as error:
                parser.error(f"{folder}: {error}")
            print(f"{os.path.basename(folder)}: {2 if back else 1} view(s), prompt={bool(description)}")
        print(f"Validated {len(bag_folders)} input(s).")
        return

    for checkpoint in ("checkpoints/RealESRGAN_x2plus.pth", "checkpoints/big-lama.pt"):
        if not os.path.isfile(checkpoint):
            parser.error(f"Missing {checkpoint}. Follow the README setup instructions from the repository root.")

    import imageio
    import numpy as np
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import render_utils, postprocessing_utils
    from mvadapter.pipelines.pipeline_texture import ModProcessConfig, TexturePipeline
    from mvadapter.utils import make_image_grid
    from inference_ig2mv_sdxl import prepare_pipeline, remove_bg, run_pipeline

    os.makedirs(args.trellis_glb_root, exist_ok=True)
    os.makedirs(args.mv_save_root, exist_ok=True)

    import time

    profile = os.environ.get("BAG3D_PROFILE") == "1"

    def profile_start():
        if not profile:
            return None
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        return time.perf_counter()

    def profile_end(stage, started, bag=None):
        if started is None:
            return
        torch.cuda.synchronize(args.device)
        print("[profile] " + json.dumps({
            "stage": stage, "bag": bag, "seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        }), flush=True)

    # ---------------- Trellis model ----------------
    setup_started = profile_start()
    print("[Trellis] Loading pipeline...")
    trellis_pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    trellis_pipe.to(args.device)

    # ---------------- MV-Adapter model(s) ----------
    print("[MV-Adapter] Preparing pipelines...")
    base_model = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_model = "madebyollin/sdxl-vae-fp16-fix"
    height = width = args.view_size

    pipe = prepare_pipeline(
        base_model=base_model,
        vae_model=vae_model,
        unet_model=None,
        lora_model=None,
        adapter_path="huanngzh/mv-adapter",
        scheduler=None,
        num_views=6,
        device=args.device,
        dtype=torch.float16,
    )

    if args.remove_bg:
        birefnet = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True
        ).to(args.device)
        transform_image = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ]
        )
        remove_bg_fn = lambda x: remove_bg(x, birefnet, transform_image, args.device)
    else:
        remove_bg_fn = None

    texture_pipe = TexturePipeline(
        upscaler_ckpt_path="./checkpoints/RealESRGAN_x2plus.pth",
        inpaint_ckpt_path="./checkpoints/big-lama.pt",
        device=args.device,
    )
    profile_end("model_setup", setup_started)

    # ---------------- Iterate bags -----------------
    print(f"Found {len(bag_folders)} bag folders under {args.ref_images_root}")

    completed = 0
    for bag_dir in bag_folders:
        try:
            bag_name = os.path.basename(bag_dir.rstrip("/"))
            print(f"\n=== {bag_name} ===")
            glb_out = os.path.join(args.trellis_glb_root, f"{bag_name}.glb")
            front_img, back_img, prompt_text = experiment_inputs(
                bag_dir, args.json_root, args.geometry, args.prompt
            )

            # Step A — Trellis (only if needed)
            if os.path.exists(glb_out) and args.skip_trellis_if_glb_exists:
                print(f"[skip trellis] GLB already exists: {glb_out}")
            else:
                geometry_started = profile_start()
                imgs = [Image.open(path).convert("RGB") for path in (front_img, back_img) if path]
                if imgs:
                    print(f"[trellis] reconstructing GLB from {len(imgs)} image(s)")
                    # ##modm testing: just use front view to generate the .glb file
                    # imgs = [imgs[0]]
                    reconstruct = trellis_pipe.run_multi_image if len(imgs) == 2 else trellis_pipe.run
                    outputs = reconstruct(
                        imgs if len(imgs) == 2 else imgs[0],
                        seed=args.trellis_seed,
                        sparse_structure_sampler_params={"steps": args.sparse_steps, "cfg_strength": args.sparse_cfg},
                        slat_sampler_params={"steps": args.slat_steps, "cfg_strength": args.slat_cfg},
                    )

                    if args.trellis_preview:
                        try:
                            video_gs = render_utils.render_video(outputs["gaussian"][0])["color"]
                            video_mesh = render_utils.render_video(outputs["mesh"][0])["normal"]
                            video = [np.concatenate([f_gs, f_mesh], axis=1) for f_gs, f_mesh in zip(video_gs, video_mesh)]
                            mp4_path = os.path.join(bag_dir, f"{bag_name}_preview.mp4")
                            imageio.mimsave(mp4_path, video, fps=30)
                            print(f"[trellis] preview → {mp4_path}")
                        except Exception as e:
                            print(f"[trellis:warn] preview failed: {e}")

                    try:
                        glb = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0])
                        glb.export(glb_out)
                        print(f"[trellis] GLB saved → {glb_out}")
                        profile_end("trellis_and_export", geometry_started, bag_name)
                    except Exception as e:
                        print(f"[trellis:fail] GLB export failed: {e}")
                        # If GLB fails, skip MV-Adapter for this bag
                        continue

            # Step B — MV-Adapter (requires: JSON + GLB + front_view)
            mesh_path = find_mesh_path(args.trellis_glb_root, bag_name)
            if mesh_path is None:
                print(f"[skip mv] Trellis GLB not found for {bag_name} under {args.trellis_glb_root}")
                continue
            print(f"[mv] mesh={os.path.basename(mesh_path)}  ref={os.path.basename(front_img)}")

            bag_out_dir = os.path.join(args.mv_save_root, bag_name)
            os.makedirs(bag_out_dir, exist_ok=True)
            save_name = f"{bag_name}_i2tex"

            # 1) MV-Adapter views
            views_started = profile_start()
            images, pos_images, normal_images, reference_image = run_pipeline(
                pipe,
                mesh_path=mesh_path,
                num_views=6,
                text=prompt_text,
                image=front_img,
                height=height,
                width=width,
                num_inference_steps=args.mv_steps,
                guidance_scale=args.mv_guidance,
                seed=args.seed,
                reference_conditioning_scale=args.reference_conditioning_scale,
                negative_prompt="watermark, ugly, deformed, noisy, blurry, low contrast",
                device=args.device,
                remove_bg_fn=remove_bg_fn,
            )

            mv_path = os.path.join(bag_out_dir, f"{save_name}.png")
            mv_normal_path = os.path.join(bag_out_dir, f"{save_name}_normal.png")
            mv_pos_path = os.path.join(bag_out_dir, f"{save_name}_pos.png")
            make_image_grid(images, rows=1).save(mv_path)
            make_image_grid(normal_images, rows=1).save(mv_normal_path)
            make_image_grid(pos_images, rows=1).save(mv_pos_path)
            profile_end("mv_adapter_and_views", views_started, bag_name)

            # 2) Texture completion
            bake_started = profile_start()
            out = texture_pipe(
                mesh_path=mesh_path,
                save_dir=bag_out_dir,
                save_name=save_name,
                uv_unwarp=True,
                preprocess_mesh=args.preprocess_mesh,
                uv_size=args.uv_size,
                rgb_path=mv_path,
                rgb_process_config=ModProcessConfig(view_upscale=True, inpaint_mode="view"),
                camera_azimuth_deg=[x - 90 for x in [0, 90, 180, 270, 180, 180]],
            )
            profile_end("texture_bake", bake_started, bag_name)
            if not os.path.isfile(out.shaded_model_save_path):
                raise FileNotFoundError(out.shaded_model_save_path)
            completed += 1
            print(f"[done] {bag_name} → {out.shaded_model_save_path}")
        
        except Exception as e:
            print(f"[failed] {bag_name}: {type(e).__name__}: {e}")
            continue

    if completed != len(bag_folders):
        raise SystemExit(f"Completed {completed}/{len(bag_folders)} bags. See failures above.")


if __name__ == "__main__":
    # good default to avoid accidental network pulls
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    main()
