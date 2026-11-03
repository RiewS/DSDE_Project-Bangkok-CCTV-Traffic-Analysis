"""Step 1 - ingest: build the image catalogue and the camera table (bronze layer).

  python -m cctv.ingest            -> data/bronze/cameras.parquet, data/bronze/images.parquet

Every image gets: camera id, capture time (from the file name), file size, image size, grey-level
mean / std, a 64-bit difference hash and the mean absolute difference to the previous frame of the
same camera (used by qc.py to find frozen cameras). Images are processed per camera in parallel.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from cctv import config

NAME_RE = re.compile(r'^(\d+)_.*_(\d{8})_(\d{6})\.jpe?g$', re.IGNORECASE)


def load_cameras() -> pd.DataFrame:
    cams = pd.read_csv(config.RAW_CAMERAS)
    placeholder = cams.location_en.str.strip().str.lower().eq('connect bmacctv')
    for c in ['location_en', 'location_detail_en']:
        cams.loc[placeholder, c] = None          # 'connect BMAcctv' is a placeholder, not a location
    cams['has_english_name'] = ~placeholder
    cams = cams.rename(columns={'image_count': 'image_count_reported'})
    cams['camera_id'] = cams.camera_id.astype(str)
    return cams.drop(columns=['ip_address'])     # internal IP addresses are not needed downstream


def _features(cam_dir: str) -> list[dict]:
    cam = os.path.basename(cam_dir)
    rows, prev = [], None
    for f in sorted(os.listdir(cam_dir), key=lambda n: (NAME_RE.match(n).groups()[1:] if NAME_RE.match(n) else ('', n))):
        m = NAME_RE.match(f)
        row = {'camera_id': cam, 'file_name': f, 'rel_path': f'{cam}/{f}',
               'file_bytes': os.path.getsize(os.path.join(cam_dir, f)),
               'parse_ok': bool(m and m.group(1) == cam),
               'ts': pd.to_datetime(m.group(2) + m.group(3), format='%Y%m%d%H%M%S') if m else pd.NaT}
        try:
            with Image.open(os.path.join(cam_dir, f)) as im:
                im.load()
                row['width'], row['height'] = im.size
                g = im.convert('L')
            a = np.asarray(g, dtype=np.float32)
            thumb = np.asarray(g.resize((64, 48)), dtype=np.float32)
            row.update(decode_ok=True, mean=float(a.mean()), std=float(a.std()), dhash=str(imagehash.dhash(g)),
                       diff_prev=float(np.abs(thumb - prev).mean()) if prev is not None else np.nan)
            prev = thumb
        except Exception as e:  # truncated / corrupt file
            row.update(decode_ok=False, error=repr(e)[:120])
        rows.append(row)
    return rows


def build_catalogue(workers: int = 8) -> pd.DataFrame:
    cam_dirs = sorted(str(p) for p in config.RAW_IMAGES.iterdir() if p.is_dir())
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for chunk in ex.map(_features, cam_dirs) for r in chunk]
    df = pd.DataFrame(rows)
    df['date'] = df.ts.dt.date.astype(str)
    df['hour'] = df.ts.dt.hour + df.ts.dt.minute / 60
    return df


def main():
    cams = load_cameras()
    cams.to_parquet(config.BRONZE / 'cameras.parquet', index=False)
    imgs = build_catalogue()
    imgs.to_parquet(config.BRONZE / 'images.parquet', index=False)
    print(f'cameras: {len(cams)} | images: {len(imgs)} | decode errors: {(~imgs.decode_ok).sum()} | '
          f'unparsed names: {(~imgs.parse_ok).sum()} | {imgs.ts.min()} -> {imgs.ts.max()}')


if __name__ == '__main__':
    sys.exit(main())
