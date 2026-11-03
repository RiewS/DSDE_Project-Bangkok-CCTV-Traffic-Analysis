"""Project paths and constants (single source of truth for every pipeline step)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('CCTV_ROOT', Path(__file__).resolve().parents[2]))
DATA = ROOT / 'data'
RAW = DATA / 'raw'
RAW_IMAGES = RAW / 'cctv_images'
RAW_CAMERAS = RAW / 'cctv_info.csv'
BRONZE = DATA / 'bronze'      # catalogue of raw images + per-image quality features
SILVER = DATA / 'silver'      # cleaned / enriched records (detections, external data)
GOLD = DATA / 'gold'          # analysis-ready aggregates (camera x time)
REPORTS = ROOT / 'reports'

TZ = 'Asia/Bangkok'
CLASSES = ['Car', 'Motorcycle', 'Bus', 'Truck', 'Tuktuk', 'Van', 'Pickup', 'Songthaew']

# quality-control thresholds (see reports/qc/qc_summary.md for their effect)
QC_LOW_CONTRAST_STD = 15.0     # grey-level std below this -> blank / "no signal" frame
QC_DARK_MEAN = 20.0
QC_BRIGHT_MEAN = 235.0
QC_FROZEN_DIFF = 0.5           # mean abs grey difference to the previous frame (64x48 thumbnail)
QC_GAP_MINUTES = 20            # a gap longer than this between two frames counts as an outage
DAY_START, DAY_END = '06:00', '21:15'
NIGHT_FROM_HOUR = 18.5         # sunset in Bangkok at the end of August is ~18:25

for _d in (BRONZE, SILVER, GOLD, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)
