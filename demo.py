"""Local upload and preview interface for the GaussCraft VGGT converter."""

from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import numpy as np
import plotly.graph_objects as go
from plyfile import PlyData
from scipy.spatial.transform import Rotation
import streamlit as st

from convert import IMAGE_EXTENSIONS, MODEL_ID


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'demo_runs'
LOCAL_MODEL = ROOT / '.models' / 'VGGT-1B'


@st.cache_resource
def inference_lock():
    # Multiple browser tabs share one CPU/GPU and one set of model weights on disk.
    return Lock()


def reconstruct(uploads):
    if len(uploads) < 2:
        raise ValueError('Choose at least two photos of the same scene.')
    RUNS.mkdir(exist_ok=True)
    run_id = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_') + uuid4().hex[:6]
    with TemporaryDirectory(dir=RUNS, prefix='.work-') as work:
        work = Path(work)
        inputs = work / 'input'
        inputs.mkdir()
        for upload in uploads:
            name = Path(upload.name.replace('\\', '/')).name
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f'Unsupported image format: {name}')
            try:
                with (inputs / name).open('xb') as target:
                    target.write(upload.getbuffer())
            except FileExistsError as exc:
                raise ValueError(f'Two photos are named {name}. Give each photo a unique filename.') from exc

        scene = work / 'result' / 'scene'
        model = str(LOCAL_MODEL) if (LOCAL_MODEL / 'model.safetensors').is_file() else MODEL_ID
        command = [sys.executable, str(ROOT / 'convert.py'), '-s', str(work),
                   '--output', str(scene), '--model', model]
        with inference_lock():
            result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            if result.returncode < 0:
                raise RuntimeError('The inference process was interrupted. Try fewer overlapping photos.')
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError(detail[-1] if detail else 'VGGT could not reconstruct these photos.')

        shutil.make_archive(str(scene), 'zip', root_dir=scene)
        scene.parent.rename(RUNS / run_id)
    return run_id


@st.cache_data(max_entries=6, show_spinner=False)
def preview(scene):
    sparse = scene / 'sparse' / '0'
    vertices = PlyData.read(sparse / 'points3D.ply')['vertex']
    # Keep orbiting responsive. The training scene contains every exported point.
    sample = vertices.data[np.linspace(0, vertices.count - 1, min(20_000, vertices.count), dtype=int)]
    rgb = [f'rgb({r},{g},{b})' for r, g, b in zip(sample['red'], sample['green'], sample['blue'])]
    fig = go.Figure(go.Scatter3d(
        x=sample['x'], y=sample['y'], z=sample['z'], mode='markers', name='Seed points',
        marker=dict(size=2, color=rgb), hoverinfo='skip',
    ))
    names = json.loads((sparse / 'image_names.json').read_text())
    centers, labels = [], []
    for line in (sparse / 'images.txt').read_text().splitlines():
        if not line.strip():
            continue
        _, qw, qx, qy, qz, tx, ty, tz, _, filename = line.split()
        world_to_cam = Rotation.from_quat(np.array([qx, qy, qz, qw], dtype=float))
        centers.append(world_to_cam.inv().apply(-np.array([tx, ty, tz], dtype=float)))
        labels.append(names[filename])
    x, y, z = np.asarray(centers).T
    fig.add_scatter3d(x=x, y=y, z=z, text=labels, name='Cameras', mode='markers',
                      marker=dict(size=5, color='#ffa55e', symbol='diamond'),
                      hovertemplate='%{text}<extra>Camera</extra>')
    axis = dict(visible=False)
    fig.update_layout(
        height=460, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='#162222',
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data', bgcolor='#162222',
                   camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=0.3, y=-0.2, z=-1.7))),
        legend=dict(orientation='h', x=0.02, y=0.98, yanchor='top', bgcolor='#162222', font_color='white'),
    )
    return fig, len(labels), vertices.count


def main():
    st.set_page_config(page_title='GaussCraft · Photo reconstruction', layout='wide')
    st.title('GaussCraft')
    st.write('Reconstruct a 3D scene from your photos with VGGT.')
    controls, viewer = st.columns([2, 3], gap='large')
    with controls:
        st.subheader('Source photos')
        st.write('Start with 3–6 overlapping views of a still subject. Move around it and keep it in frame.')
        uploads = st.file_uploader('Choose photos', accept_multiple_files=True,
                                   type=sorted(ext[1:] for ext in IMAGE_EXTENSIONS))
        if st.button('Reconstruct scene', type='primary', disabled=len(uploads) < 2):
            try:
                with st.spinner('Estimating cameras and reconstructing the point cloud…', show_time=True):
                    st.session_state['selected_scene'] = reconstruct(uploads)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(str(exc))
        st.caption('Photos are processed on this computer. Larger sets take more memory and time.')

    with viewer:
        st.subheader('Reconstruction')
        runs = sorted((p.name for p in RUNS.glob('*/') if not p.name.startswith('.')
                       and (p / 'scene.zip').is_file()), reverse=True)
        if not runs:
            st.info('Choose your photos and select Reconstruct scene to see the point cloud.')
            return
        selected = st.selectbox('Saved scene', runs, key='selected_scene')
        scene = RUNS / selected / 'scene'
        figure, cameras, points = preview(scene)
        st.plotly_chart(figure, theme=None, config={'displaylogo': False, 'scrollZoom': True})
        st.caption(f'{cameras} cameras · {points:,} seed points · Drag to orbit and scroll to zoom.')
        with scene.with_suffix('.zip').open('rb') as archive:
            st.download_button('Download training scene (.zip)', archive,
                               file_name=f'gausscraft-{selected}.zip', mime='application/zip')
        st.code(str(scene), language=None)


if __name__ == '__main__':
    main()
