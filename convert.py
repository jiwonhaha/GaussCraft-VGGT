"""Prepare a GaussCraft scene from unposed photographs using VGGT."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from plyfile import PlyData, PlyElement


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp'}
MODEL_ID = 'facebook/VGGT-1B'


def prepare_images(paths, stage, resize):
    factors = (1, 2, 4, 8) if resize else (1,)
    folders = {n: stage / ('images' if n == 1 else f'images_{n}') for n in factors}
    for folder in folders.values():
        folder.mkdir()

    image_names = {}
    for index, path in enumerate(paths, start=1):
        # GaussCraft splits names at spaces and the first dot. Keep a reversible mapping.
        name = f'{index:06d}.png'
        image_names[name] = path.name
        with Image.open(path) as source:
            rgba = ImageOps.exif_transpose(source).convert('RGBA')
            image = Image.new('RGB', rgba.size, 'white')
            image.paste(rgba, mask=rgba.getchannel('A'))
            image.save(folders[1] / name)
            for n in factors[1:]:
                size = tuple(max(1, round(d / n)) for d in image.size)
                image.resize(size, Image.Resampling.LANCZOS).save(folders[n] / name)
    return image_names


def predict(paths, model_id, device):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Select --device cpu or use a CUDA-enabled PyTorch install.')
    print(f'Running VGGT on {device} with {len(paths)} views', flush=True)
    images, boxes = load_and_preprocess_images_square(paths, target_size=518)
    model = VGGT.from_pretrained(model_id, enable_point=False, enable_track=False).eval().to(device)
    precision = nullcontext()
    if device == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        precision = torch.autocast('cuda', dtype=dtype)
    with torch.inference_mode(), precision:
        predictions = model(images.to(device))
        poses = predictions['pose_enc'].float()
        extrinsics, intrinsics = pose_encoding_to_extri_intri(poses, images.shape[-2:])

    def array(tensor):
        return tensor[0].float().cpu().numpy()

    # VGGT encodes xyzw. GaussCraft reads unit quaternions in wxyz order.
    quaternions = array(poses[..., [6, 3, 4, 5]])
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    colors = images.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    return (array(extrinsics), array(intrinsics), quaternions, array(predictions['depth'])[..., 0],
            array(predictions['depth_conf']), colors, boxes.numpy())


def write_geometry(folder, names, predictions, min_confidence, max_points):
    extrinsics, intrinsics, quats, depths, confidence, colors, boxes = predictions
    if (not all(np.isfinite(a).all() for a in (extrinsics, intrinsics, quats))
            or (intrinsics[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError('VGGT predicted invalid camera parameters.')

    valid = np.isfinite(depths) & (depths > 0) & np.isfinite(confidence)
    height, width = depths.shape[1:]
    x, y = np.arange(width), np.arange(height)
    with (folder / 'cameras.txt').open('w') as cameras, (folder / 'images.txt').open('w') as images:
        for i, name in enumerate(names):
            x1, y1, x2, y2, original_w, original_h = boxes[i]
            valid[i] &= (x >= x1) & (x < x2) & ((y >= y1) & (y < y2))[:, None]
            sx, sy = original_w / (x2 - x1), original_h / (y2 - y1)
            k = intrinsics[i]
            params = [k[0, 0] * sx, k[1, 1] * sy, (k[0, 2] - x1) * sx, (k[1, 2] - y1) * sy]
            camera_id = i + 1
            print(camera_id, 'PINHOLE', int(original_w), int(original_h), *params, file=cameras)
            print(camera_id, *quats[i], *extrinsics[i, :, 3], camera_id, name, file=images)
            print(file=images)  # Empty 2D observation list.

    if not valid.any():
        raise ValueError('VGGT predicted no finite, positive depths with finite confidence on the photographs.')
    if min_confidence is None:
        min_confidence = np.median(confidence[valid])
    indices = np.flatnonzero(valid & (confidence >= min_confidence))
    # GaussCraft initializes each Gaussian's scale from its three nearest neighbors.
    if len(indices) < 4:
        raise ValueError('Fewer than four valid depth samples. Try a lower --min-confidence or more overlapping views.')
    if len(indices) > max_points:
        indices = np.random.default_rng(0).choice(indices, max_points, replace=False)
    view, row, col = np.unravel_index(indices, depths.shape)
    k = intrinsics[view]
    rays = np.column_stack(((col - k[:, 0, 2]) / k[:, 0, 0],
                            (row - k[:, 1, 2]) / k[:, 1, 1], np.ones(len(view))))
    camera_xyz = rays * depths[view, row, col, None]
    # VGGT predicts world-to-camera transforms. For row vectors, X_world = (X_cam - t) R.
    xyz = np.einsum('ni,nij->nj', camera_xyz - extrinsics[view, :, 3], extrinsics[view, :, :3])
    attributes = [(n, 'f4') for n in ('x', 'y', 'z', 'nx', 'ny', 'nz')]
    attributes += [(n, 'u1') for n in ('red', 'green', 'blue')]
    vertices = np.zeros(len(xyz), dtype=attributes)
    for axis, color, coord, channel in zip('xyz', ('red', 'green', 'blue'), xyz.T, colors[view, row, col].T):
        vertices[axis] = coord
        vertices[color] = channel
    PlyData([PlyElement.describe(vertices, 'vertex')]).write(folder / 'points3D.ply')
    return len(vertices)


def convert(source, output, model_id, device, min_confidence, max_points, resize):
    if max_points < 4 or (min_confidence is not None and not np.isfinite(min_confidence)):
        raise ValueError('Use --max-points of at least 4 and a finite --min-confidence.')
    input_dir = source / 'input'
    if not input_dir.is_dir() and output is not None:
        input_dir = source / 'images'
    if not input_dir.is_dir():
        raise ValueError(f'Image directory does not exist: {input_dir}')
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(paths) < 2:
        raise ValueError(f'GaussCraft needs at least two overlapping views in {input_dir}.')

    dest = source if output is None else output
    outputs = ['images', *(['images_2', 'images_4', 'images_8'] if resize else []), 'sparse']
    if output is not None and os.path.lexists(output):
        raise FileExistsError(f'Choose a new directory for --output: {output}')
    if output is None and any(os.path.lexists(dest / name) for name in outputs):
        raise FileExistsError('This scene already has output files. Use --output with a new directory.')

    # Publish only after inference and export succeed. Publish sparse last because it marks a trainable scene.
    stage_parent = source if output is None else output.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage_parent, prefix='.vggt-') as tmp:
        stage = Path(tmp) / 'scene'
        stage.mkdir()
        names = prepare_images(paths, stage, resize)
        folder = stage / 'sparse' / '0'
        folder.mkdir(parents=True)
        (folder / 'image_names.json').write_text(json.dumps(names, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        predictions = predict([stage / 'images' / name for name in names], model_id, device)
        count = write_geometry(folder, names, predictions, min_confidence, max_points)
        if output is not None:
            stage.rename(output)
        else:
            moved = []
            try:
                for name in outputs:
                    (stage / name).rename(dest / name)
                    moved.append(name)
            except BaseException:
                for name in reversed(moved):
                    (dest / name).rename(stage / name)
                raise
    print(f'Prepared {dest} with {len(names)} cameras and {count} seed points.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', '--source_path', type=Path, required=True, help='scene containing input/ photographs')
    parser.add_argument('--output', type=Path, help='write a separate scene to this new directory')
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face VGGT model ID or local pretrained directory')
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    devices.add_argument('--no_gpu', dest='device', action='store_const', const='cpu')
    parser.add_argument('--min-confidence', type=float, help='minimum depth confidence (default: scene median)')
    parser.add_argument('--max-points', type=int, default=100_000, help='maximum number of initialization points')
    parser.add_argument('--resize', action='store_true', help='also produce images_2, images_4 and images_8')
    args = parser.parse_args()
    try:
        convert(args.source_path, args.output, args.model, args.device, args.min_confidence, args.max_points, args.resize)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
