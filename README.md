# Bag3D: Training-Free 3D Fashion Bag Generation from Dual-View Images and Structured Attributes

Bag3D generates a textured GLB from front and back product photos and a short description of the back panel. It uses pretrained models without additional training or fine-tuning.

Try the [five BagView tote bags](sample/) without requesting the full dataset. For the complete collection, see [BagView access](#bagview-access).

![Bag3D interactive mesh preview](assets/3d_bag_demo.gif)

## Method

1. **Views and attributes.** The paper uses MiniCPM-V-2.6 to propose view labels and structured descriptions, with manual verification of the front/back pairs. This release consumes prepared JSON files; it does not include the annotation or manual verification workflow.
2. **Mesh generation.** TRELLIS alternates between front- and back-image conditioning across denoising steps in both sampling stages. It produces one mesh without merging separate reconstructions or requiring calibrated input cameras.
3. **Texture generation.** SDXL and MV-Adapter generate six views conditioned on the mesh, front image, and back-view description. These views are projected and blended into a UV atlas, with inpainting for uncovered regions. The batch defaults are 512 x 512 for synthesized views and 4096 x 4096 for the UV atlas.

![Bag3D pipeline diagram](assets/model.jpg)

## Setup

Use Linux, Python 3.10, and an NVIDIA GPU with CUDA. Run commands from the repository root.

1. Follow the [TRELLIS setup instructions](https://github.com/microsoft/TRELLIS) to create a compatible PyTorch environment and install the CUDA extensions. A copy of the upstream [setup script](vendor/TRELLIS/setup.sh) is included if needed.
2. In the same environment, install `pip install -r vendor/MVAdapter/requirements.txt` and follow the [MV-Adapter setup instructions](https://github.com/huanngzh/MV-Adapter) for CV-CUDA. Keep the PyTorch build compatible with the TRELLIS extensions.
3. Download the texture checkpoints into `checkpoints/`. Model weights are not bundled.

   ```bash
   mkdir -p checkpoints
   curl -fL -o checkpoints/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
   curl -fL -o checkpoints/big-lama.pt https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
   ```

The first run needs network access for TRELLIS, SDXL, the SDXL VAE, MV-Adapter, BiRefNet and DINOv2. Use only model sources you trust: BiRefNet enables remote model code. Set `HF_HUB_OFFLINE=1` only after caching the Hugging Face weights. For reference, the inference imports were checked with PyTorch 2.4.0, Transformers 4.57.0 and Diffusers 0.35.2.

## Run the Samples

From the repository root, check all five image pairs and their annotations. This check needs only Python and Pillow, not CUDA or model weights.

```bash
python -m pip install Pillow
python bag_unified_pipeline.py --check_inputs
```

Expect `Validated 5 input(s).` After completing [Setup](#setup), run the following command for all five bags, or append `--limit 1` for the first bag only:

```bash
python bag_unified_pipeline.py
```

The first result is `outputs/bag3d/10311468_1604232_480/10311468_1604232_480_i2tex_shaded.glb`. Open it in Blender or a glTF viewer. Each product also has RGB, normal and position grids. The samples demonstrate inference, not the full evaluation set.

The sample defaults require both views and the annotated prompt. TRELLIS uses seed 1, 12 steps per stage and guidance 7.5/3.0. MV-Adapter uses seed 42, 50 steps and guidance 3.0. To regenerate geometry after changing images or settings, pass `--no-skip_trellis_if_glb_exists`. Use separate output roots for different experiments.

## Use Your Own Images

Put your own product photos at `inputs/images/bag_001/front.jpg` and `inputs/images/bag_001/back.jpg`. Add `inputs/images/bag_001/labels.json`:

```json
{"front_view": "front.jpg", "back_view": "back.jpg"}
```

Add `inputs/annotations/bag_001.json` with the same bag ID:

```json
{"back view": "Smooth leather back panel with a horizontal zip pocket."}
```

```bash
python bag_unified_pipeline.py --geometry dual --prompt annotated \
  --ref_images_root inputs/images --json_root inputs/annotations \
  --trellis_glb_root outputs/trellis --mv_save_root outputs/bag3d \
  --device cuda:0 --limit 1
```

The textured asset is `outputs/bag3d/bag_001/bag_001_i2tex_shaded.glb`. The intermediate mesh is `outputs/trellis/bag_001.glb`. Remove `--limit 1` for batch processing. Use `--geometry front` for single-view reconstruction or `--prompt none` to disable the description.

## Render and Evaluate

Install Blender with Cycles and CUDA support (the original render workflow used Blender 3.0.1). Put exactly one textured GLB in each `renders/Tote_Bags/<bag_id>/` folder. Use `--blender /path/to/blender` if Blender is not on `PATH`.

```bash
python render_mdm.py --root_dir renders/Tote_Bags --camera_azimuth_deg 0 --render_name front_view.jpg
python render_mdm.py --root_dir renders/Tote_Bags --camera_azimuth_deg 180 --render_name back_view.jpg
```

For a benchmark cohort, put the reference images and their `labels.json` files in `references/Tote_Bags/<bag_id>/` using the same bag IDs. Install the evaluation packages with `pip install scipy scikit-learn scikit-image pandas openpyxl lpips tqdm`, in addition to PyTorch, torchvision, NumPy, and Pillow. Then run:

```bash
python evaluation/eval.py --ref_root_base references --gen_root_base renders \
  --categories Tote_Bags --method Ours --out_xlsx outputs/bag3d_metrics.xlsx
```

Use multiple matched bags for distribution metrics. The evaluator fetches its Inception checkpoint if needed and reports PSNR, SSIM, LPIPS, FID, and KID separately for front and back. It repeats sampling five times with up to 200 matched pairs per category and view. These are image-based metrics, not direct measurements of 3D geometry.

## Repository Layout

| Path | Purpose |
| --- | --- |
| [bag_unified_pipeline.py](bag_unified_pipeline.py) | Batch generation from labeled photos to textured GLBs |
| [inference_ig2mv_sdxl.py](inference_ig2mv_sdxl.py) | SDXL/MV-Adapter view synthesis helpers |
| [trellis/](trellis/) and [mvadapter/](mvadapter/) | Runtime code used by the pipeline |
| [render_mdm.py](render_mdm.py) and [blender_script/](blender_script/) | Evaluation image rendering |
| [evaluation/](evaluation/) and [eval_compare.py](eval_compare.py) | Image metrics and workbook comparison |
| [dataset_toolkits/](dataset_toolkits/) | Supporting dataset utilities; not a BagView downloader |
| [vendor/](vendor/) | Upstream setup files and license texts |

## BagView Access

BagView contains multi-view retail photographs and structured metadata, not ground-truth meshes. Only five Tote_Bags examples are included here. The full dataset is available by application for **research only**.

1. Complete and sign the [BagView Research Use Agreement](BAGVIEW_AGREEMENT.md).
2. Email the signed agreement to [calvin.wong@polyu.edu.hk](mailto:calvin.wong@polyu.edu.hk) with subject `BagView dataset access request`. Include your name, affiliation, institutional email and a short description of the research project.
3. After approval, the authors will email an authorized download link. Do not share the link or redistribute the dataset. Do not post signed forms or personal information in GitHub issues.

## Licenses

Third-party code is covered by its respective license: [TRELLIS](vendor/TRELLIS/LICENSE), [MV-Adapter](vendor/MVAdapter/LICENSE), and [FlexiCubes](trellis/representations/mesh/flexicubes/LICENSE.txt). A license for the original Bag3D code has not yet been specified.