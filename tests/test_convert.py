import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData

import convert


def example_predictions(paths, model_id, device):
    # Two 8x4 images center-padded and resized to 4x4. Only rows 1 and 2 are real.
    extrinsics = np.array([[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]],
                           [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]], dtype=float)
    k = np.array([[2, 0, 2], [0, 4, 2], [0, 0, 1]], dtype=float)
    quats = np.array([[2**-0.5, 0, 0, 2**-0.5], [1, 0, 0, 0]])
    depth = np.full((2, 4, 4), 2.0)
    confidence = np.zeros_like(depth)
    confidence[:, 0, :] = 10  # Padding must never seed Gaussians.
    confidence[0, 1, 2] = 8
    confidence[1, 2, :] = 9
    confidence[0, 2, 0] = 10
    depth[0, 2, 0] = np.nan
    colors = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    colors[0, 1, 2] = [11, 22, 33]
    colors[1, 2, 1] = [44, 55, 66]
    return (extrinsics, np.stack([k, k]), quats, depth, confidence, colors,
            np.array([[0, 1, 4, 3, 8, 4]] * 2))


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scene = Path(self.tmp.name) / 'raw'
        self.inputs = self.scene / 'input'
        self.inputs.mkdir(parents=True)
        for name in ('b.png', 'a view.jpg'):
            Image.new('RGB', (8, 4), 'green').save(self.inputs / name)

    def run_converter(self, **kwargs):
        options = dict(output=None, model_id='test', device='cpu', min_confidence=5, max_points=100, resize=False)
        with patch.object(convert, 'predict', side_effect=example_predictions):
            convert.convert(self.scene, **(options | kwargs))

    def test_geometry_and_image_pairing(self):
        self.run_converter(resize=True)
        sparse = self.scene / 'sparse' / '0'
        self.assertEqual(json.loads((sparse / 'image_names.json').read_text()),
                         {'000001.png': 'a view.jpg', '000002.png': 'b.png'})
        for folder, size in [('images', (8, 4)), ('images_2', (4, 2)), ('images_8', (1, 1))]:
            with Image.open(self.scene / folder / '000001.png') as image:
                self.assertEqual(image.size, size)
        self.assertEqual((sparse / 'cameras.txt').read_text().splitlines()[0].split()[:4],
                         ['1', 'PINHOLE', '8', '4'])
        params = (sparse / 'cameras.txt').read_text().splitlines()[0].split()[4:]
        np.testing.assert_allclose(np.array(params, dtype=float), [4, 8, 4, 2])
        poses = (sparse / 'images.txt').read_text().splitlines()
        self.assertEqual(poses[1::2], ['', ''])
        self.assertEqual(poses[0].split()[-2:], ['1', '000001.png'])
        np.testing.assert_allclose(np.array(poses[0].split()[1:8], dtype=float),
                                   [2**-0.5, 0, 0, 2**-0.5, 1, 2, 3])
        vertices = PlyData.read(sparse / 'points3D.ply')['vertex']
        np.testing.assert_allclose(np.column_stack([vertices[n] for n in 'xyz']),
                                   [[-2.5, 1, -1], [-2, 0, 2], [-1, 0, 2], [0, 0, 2], [1, 0, 2]])
        np.testing.assert_array_equal(np.column_stack([vertices[n] for n in ('red', 'green', 'blue')]),
                                      [[11, 22, 33], [0, 0, 0], [44, 55, 66], [0, 0, 0], [0, 0, 0]])

    def test_failed_export_can_be_retried(self):
        with self.assertRaisesRegex(ValueError, 'Fewer than four valid depth'):
            self.run_converter(min_confidence=100)
        self.assertEqual(list(self.scene.iterdir()), [self.inputs])
        self.run_converter(max_points=4, min_confidence=None)
        self.assertEqual(PlyData.read(self.scene / 'sparse/0/points3D.ply')['vertex'].count, 4)
        with self.assertRaises(FileExistsError):
            self.run_converter()

    def test_separate_output_from_existing_images(self):
        self.inputs.rename(self.scene / 'images')
        sparse = self.scene / 'sparse' / '0'
        sparse.mkdir(parents=True)
        (sparse / 'cameras.bin').write_bytes(b'old model')
        output = self.scene.parent / 'vggt'
        self.run_converter(output=output)
        self.assertTrue((output / 'sparse/0/points3D.ply').is_file())
        self.assertEqual((sparse / 'cameras.bin').read_bytes(), b'old model')
        with self.assertRaises(FileExistsError):
            self.run_converter(output=output)

    def test_pinned_gausscraft_reader(self):
        loader_path = Path(convert.__file__).parent / 'third_party/GaussCraft/scene/colmap_loader.py'
        if not loader_path.is_file():
            self.skipTest('Initialize the GaussCraft submodule to exercise its reader.')
        spec = importlib.util.spec_from_file_location('gausscraft_colmap_loader', loader_path)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self.run_converter()
        folder = self.scene / 'sparse/0'
        views = loader.read_extrinsics_text(folder / 'images.txt')
        cameras = loader.read_intrinsics_text(folder / 'cameras.txt')
        view = views[1]
        self.assertTrue((self.scene / 'images' / view.name).is_file())
        self.assertEqual(cameras[view.camera_id].model, 'PINHOLE')
        world_point = np.array([-2.5, 1, -1])
        camera_point = view.qvec2rotmat() @ world_point + view.tvec
        fx, fy, cx, cy = cameras[view.camera_id].params
        pixel = camera_point[:2] / camera_point[2] * [fx, fy] + [cx, cy]
        np.testing.assert_allclose(pixel, [4, 0], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
