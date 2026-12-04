"""从固定版本的 VisDrone-VID 取与 DET 源编号无交集的视频进行冻结复核。"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import sleep

import cv2
import numpy as np
from pycocotools.coco import COCO
import requests

from scripts.reproduce.esod.evaluate_visdrone import VISDRONE_NAMES, prepare_image
from scripts.reproduce.sahi.evaluate_visdrone import ROOT


REPO = 'huseyincavus/visdrone2019-vid'
REVISION = 'b3043432df7672418382feb1ccfb29a9573a0110'
FOLDER = Path(__file__).with_name('outputs') / 'vid-independent'


def fetch(path):
    for attempt in range(4):
        host = ('huggingface.co', 'hf-mirror.com')[attempt % 2]
        try:
            response = requests.get(f'https://{host}/{path}', timeout=25)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            sleep(1 + attempt)


def prepare():
    index = json.loads(fetch(f'api/datasets/{REPO}/revision/{REVISION}'))
    if index['sha'] != REVISION:
        raise ValueError('VID 索引版本不符')
    paths = sorted(item['rfilename'] for item in index['siblings'])
    det_root = ROOT / 'data/visdrone/images'
    det = set()
    det_files = []
    for split, count in [('train', 6471), ('val', 548), ('test', 1610)]:
        files = list((det_root / split).glob('*.jpg'))
        if len(files) != count:
            raise ValueError(f'缺少完整 DET {split}，无法排除同源视频')
        det.update(f.stem.split('_')[0] for f in files)
        det_files.extend(files)
    labels = [p for p in paths if '/annotations/' in p and p.endswith('.txt') and
              p.split('/')[0] in ('VisDrone2019-VID-val', 'VisDrone2019-VID-test-dev') and
              Path(p).stem.split('_')[0].removeprefix('uav') not in det]
    if len(labels) != 7:
        raise ValueError(f'源编号审计预期 7 段，实际 {len(labels)}')
    FOLDER.mkdir(parents=True, exist_ok=True)
    base = f'datasets/{REPO}/resolve/{REVISION}/'
    jobs = []
    for label in labels:
        sequence = Path(label).stem
        frames = [p for p in paths if f'/sequences/{sequence}/' in p and p.endswith('.jpg')]
        selected = [frames[i] for i in np.linspace(0, len(frames)-1, 24).round().astype(int)]
        rows = {}
        for line in fetch(base + label).decode('utf-8-sig').splitlines():
            frame, track, x, y, w, h, use, cls, trunc, occ = map(int, line.rstrip(', ').split(','))
            # VID 的 track ID 不参与逐帧检测。无效或忽略区域按 DET 评测入口涂灰。
            category = cls if use else 0
            rows.setdefault(frame, []).append(f'{x},{y},{w},{h},{use},{category},{trunc},{occ}')
        for frame in selected:
            target = FOLDER / f'{sequence}-{Path(frame).name}'
            target.with_suffix('.txt').write_text('\n'.join(rows.get(int(Path(frame).stem), [])), encoding='utf8')
            jobs.append((frame, target))

    def download(job):
        source, target = job
        if not target.is_file() or cv2.imread(str(target)) is None:
            data = fetch(base + source)
            if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError(source)
            tmp = target.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(target)
        return dict(source=source, file=target.name, image_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    label_sha256=hashlib.sha256(target.with_suffix('.txt').read_bytes()).hexdigest())

    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(download, jobs))
    # 即使源编号不同，也排除与本地 DET 三个划分字节相同的照片。
    unique = {frame['image_sha256'] for frame in manifest}
    if len(unique) != len(manifest):
        raise ValueError('复核抽帧存在重复照片')
    for file in det_files:
        with file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() in unique:
                raise ValueError(f'与 DET 照片重复 {file}')
    (FOLDER / 'manifest.json').write_text(json.dumps(dict(revision=REVISION, frames=manifest), indent=2), encoding='utf8')


def read_review(limit=None):
    manifest = json.loads((FOLDER / 'manifest.json').read_text(encoding='utf8'))
    if manifest['revision'] != REVISION or len(manifest['frames']) != 168:
        raise ValueError('需要完整的独立视频复核清单')
    gt = COCO()
    gt.dataset = dict(info={}, images=[], annotations=[], categories=[dict(id=i, name=s) for i, s in enumerate(VISDRONE_NAMES, 1)])
    images = []
    for i, frame in enumerate(manifest['frames'][:limit], 1):
        file = FOLDER / frame['file']
        for path, key in ((file, 'image_sha256'), (file.with_suffix('.txt'), 'label_sha256')):
            if hashlib.sha256(path.read_bytes()).hexdigest() != frame[key]:
                raise ValueError(f'视频复核文件校验失败 {path}')
        image, boxes = prepare_image(file, file.with_suffix('.txt'))
        images.append(image)
        gt.dataset['images'].append(dict(id=i, file_name=file.name, height=image.shape[0], width=image.shape[1]))
        for cls, box in boxes:
            gt.dataset['annotations'].append(dict(id=len(gt.dataset['annotations'])+1, image_id=i,
                                                  category_id=cls, bbox=box, area=box[2]*box[3], iscrowd=0))
    gt.createIndex()
    return images, gt


if __name__ == '__main__':
    prepare()
