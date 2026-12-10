# GaussCraft with VGGT

Convert overlapping photographs into a GaussCraft training scene with VGGT. The converter estimates a pinhole camera for each view and back-projects confident depth samples into a colored seed cloud. GaussCraft reads the results from its usual `images/` and `sparse/0/` directories. Preprocessing requires neither COLMAP nor pycolmap.

## Install the converter

Use Python 3.10 or 3.11 in a separate environment from GaussCraft’s CUDA trainer. Run these commands from the repository root.

```bash
git submodule update --init third_party/GaussCraft
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first conversion downloads the approximately 5 GB weights for [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B). For offline use, pass `--model /path/to/checkpoint-directory` with `model.safetensors` in that directory.

## Try your photos in the local demo

From the repository root, install the demo dependencies once and start the app.

```bash
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python -m streamlit run demo.py --server.port 8501
```

Open [the local demo](http://127.0.0.1:8501), drop in 3–6 overlapping photos of a still subject, and select **Reconstruct scene**. Two views are the minimum. Drag the point cloud to orbit and hover over an orange camera marker to identify its photo.

Use **Download training scene (.zip)** to move the result to another machine, or pass the displayed scene directory directly to GaussCraft's `train.py -s`. Completed scenes persist in `demo_runs/` and appear in the **Saved scene** menu after a restart. The preview shows up to 20,000 points. The archive includes the full exported cloud.

The server listens on this computer's loopback address. If `.models/VGGT-1B/model.safetensors` exists, the demo uses those local weights. Otherwise it loads the default checkpoint from the Hugging Face cache or downloads it on the first run. Press **Ctrl+C** in the server terminal to stop it.

## Convert photographs

Place at least two overlapping views of a static scene in a flat `input/` directory. Use pinhole or already-undistorted photographs. VGGT estimates focal lengths and poses, and this pipeline does not correct lens distortion.

```text
/data/statue/
└── input/
    ├── front.jpg
    ├── left.jpg
    └── right.jpg
```

```bash
python convert.py -s /data/statue
```

The converter writes full-resolution, EXIF-oriented RGB images to `images/`. Under `sparse/0/`, it writes `cameras.txt` and `images.txt` in GaussCraft’s supported COLMAP text format, plus `points3D.ply` for initialization. Images get numeric IDs in filename order. `image_names.json` maps each output filename to the source photograph.

To reconstruct an existing scene alongside an earlier reconstruction, choose a new output directory. With `--output`, the converter reads `input/` if present and otherwise reads `images/`.

```bash
python convert.py -s /data/statue --output /data/statue-vggt
```

All views run together in a single VGGT inference so their poses and points share one coordinate system. GPU memory use grows with the number of views. If a scene exceeds available memory, select a smaller set that retains overlap across the scene.

| Option | Effect |
| --- | --- |
| `--device cpu` | Run on CPU. The default uses CUDA when available and CPU otherwise. |
| `--min-confidence N` | Override the scene-relative cutoff. By default the converter keeps samples at or above the median confidence among valid, unpadded pixels. |
| `--max-points N` | Cap the seed cloud size. The default is 100,000 points, sampled reproducibly. |
| `--resize` | Also write `images_2/`, `images_4/` and `images_8/` for lower-resolution training. |

## Train GaussCraft

In a working GaussCraft CUDA environment, run the bundled trainer from this repository’s root. Set `-s` to the directory produced by the converter.

```bash
deactivate
conda activate surfel_splatting
python third_party/GaussCraft/train.py -s /data/statue -m /data/runs/statue
```

For a fresh CUDA training environment, follow the 2D Gaussian Splatting installation using its recursive checkout, which supplies the rasterizer and nearest-neighbor extension sources. In that environment, install GaussCraft’s rotation dependency with `python -m pip install roma`, then run the bundled trainer above. [2D Gaussian Splatting installation](https://github.com/hbb1/2d-gaussian-splatting#installation) · [GaussCraft setup](https://github.com/jiwonhaha/GaussCraft#installation)

## Test

```bash
python -m unittest discover -s tests -v
```
