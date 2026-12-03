"""Independent accuracy-session v1 files; never overwrite source captures."""
from datetime import datetime
from pathlib import Path
import json
import re

import cv2
import numpy as np

from camera.measurement import MeasurementFrame
from camera.capture import valid_xyz
from project_paths import CAPTURES


def create_session(root=None):
    root = Path(CAPTURES if root is None else root)
    root.mkdir(parents=True, exist_ok=True)
    stem = '精度测试_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    for i in range(10000):
        path = root / (stem if i == 0 else f'{stem}_{i}')
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise FileExistsError('无法创建唯一实验目录')


def save_frame(session, label, frame):
    frame.validate()
    label = label.strip()
    if not label or len(label) > 80 or re.search(r'[<>:"/\\|?*\x00-\x1f]', label) or label.endswith('.'):
        raise ValueError('请输入有效名称（不含路径分隔符，最多 80 字）')
    session = Path(session)
    numbers = [int(m.group(1)) for p in session.iterdir()
               if (m := re.fullmatch(re.escape(label) + r'_(\d+)', p.name))]
    index = max(numbers, default=0) + 1
    while True:
        path = session / f'{label}_{index}'
        try:
            path.mkdir()
            break
        except FileExistsError:
            index += 1
    marker = path / 'INCOMPLETE'
    marker.touch()
    for name, array in [('2d.png', frame.image_bgr), ('aligned_bgr.png', frame.aligned_bgr),
                        ('depth_mm.tiff', frame.depth_mm.astype(np.float32))]:
        ok, encoded = cv2.imencode(Path(name).suffix, array)
        if not ok:
            raise OSError(f'写入失败：{name}')
        encoded.tofile(path / name)
    np.savez_compressed(path / 'geometry.npz', xyz_aligned_mm=frame.xyz_mm)
    # Portable binary PLY for external inspection. NPZ preserves organized indices/NaNs.
    mask = valid_xyz(frame.xyz_mm)
    xyz = frame.xyz_mm[mask]
    rgb = frame.aligned_bgr[mask][:, ::-1]
    vertices = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for i, key in enumerate(('x', 'y', 'z')):
        vertices[key] = xyz[:, i]
    for i, key in enumerate(('red', 'green', 'blue')):
        vertices[key] = rgb[:, i]
    with (path / 'cloud.ply').open('wb') as stream:
        stream.write(('ply\nformat binary_little_endian 1.0\ncomment units mm\n'
                      f'element vertex {len(xyz)}\nproperty float x\nproperty float y\n'
                      'property float z\nproperty uchar red\nproperty uchar green\n'
                      'property uchar blue\nend_header\n').encode('ascii'))
        vertices.tofile(stream)
    (path / 'metadata.json').write_text(json.dumps({
        'format': 'accuracy_capture', 'schema_version': 1, 'unit': 'mm',
        'coordinate_frame': 'SDK camera reference frame', 'label': label, 'index': index,
        'captured_at': frame.captured_at, 'saved_at': datetime.now().astimezone().isoformat(),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    marker.unlink()
    return path


def load_frame(path):
    path = Path(path)
    if (path / 'INCOMPLETE').exists():
        raise ValueError('此帧保存不完整')
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    if (meta.get('format'), meta.get('schema_version'), meta.get('unit')) != ('accuracy_capture', 1, 'mm'):
        raise ValueError('不支持的精度采集格式')
    arrays = []
    for name in ('2d.png', 'depth_mm.tiff', 'aligned_bgr.png'):
        array = cv2.imdecode(np.fromfile(path / name, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise ValueError(f'无法读取 {name}')
        arrays.append(array)
    with np.load(path / 'geometry.npz', allow_pickle=False) as geometry:
        xyz = geometry['xyz_aligned_mm'].copy()
    return MeasurementFrame(*arrays, xyz, captured_at=meta.get('captured_at')).validate()


def list_frames(session):
    return sorted((p for p in Path(session).iterdir() if p.is_dir() and
                   (p / 'metadata.json').exists() and not (p / 'INCOMPLETE').exists()),
                  key=lambda p: (p.name.rsplit('_', 1)[0],
                                 int(p.name.rsplit('_', 1)[-1]) if p.name.rsplit('_', 1)[-1].isdigit() else 0))
