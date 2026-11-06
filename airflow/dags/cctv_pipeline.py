r"""Bangkok CCTV pipeline: raw images -> bronze (catalogue + QC) -> silver (external data, detections) -> gold (camera x hour).

  check_raw -> ingest -> qc ---------------------------------------------\
            \-> scrape.[weather_air, osm_roads, wikipedia, osm_pois, osm_context,
                        osm_places, wikidata, wikidata_images, air4thai] -> summary --> aggregate -> validate_gold
  get_predictions (student model output, from disk or Kaggle) -> evaluate_model -/                      -> analyze

The detector runs on a Kaggle GPU (notebooks/train_student_kaggle.ipynb); this DAG fetches its output instead of
running inference on the CPU. The data is a fixed week, so the DAG is triggered manually (schedule=None); for a live
camera feed the same tasks would run @hourly on the newest images. Every task is idempotent: ingest / qc are skipped
when their outputs are newer than their inputs (unless full_refresh), and the scrapers read their raw-response cache.
"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.models.param import Param
from airflow.operators.python import PythonOperator
from airflow.utils.task_group import TaskGroup

PROJECT = Path(os.environ.get('CCTV_ROOT', '/opt/project'))
sys.path.insert(0, str(PROJECT / 'src'))

from cctv import config  # noqa: E402

STUDENT_OUT = config.DATA / 'models' / 'student' / 'student_out'
KERNEL = 'chinnakrit/dsde-project-student'


def _newer(out: Path, *inputs: Path) -> bool:
    return out.exists() and all(out.stat().st_mtime >= i.stat().st_mtime for i in inputs if i.exists())


def check_raw():
    assert config.RAW_CAMERAS.exists(), f'missing {config.RAW_CAMERAS}: download the raw data (see README)'
    cams = [d for d in config.RAW_IMAGES.iterdir() if d.is_dir()]
    n = sum(1 for d in cams for f in d.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg'))
    assert n > 0, f'no images in {config.RAW_IMAGES}'
    print(f'{len(cams)} camera folders, {n:,} images')
    return n


def ingest(params, ti):
    out = config.BRONZE / 'images.parquet'
    if not params['full_refresh'] and out.exists():
        import pandas as pd
        if len(pd.read_parquet(out, columns=['camera_id'])) == ti.xcom_pull(task_ids='check_raw'):
            raise AirflowSkipException('bronze catalogue is up to date (same number of images)')
    from cctv import ingest as m
    m.main()


def qc(params):
    if not params['full_refresh'] and _newer(config.BRONZE / 'images_qc.parquet', config.BRONZE / 'images.parquet'):
        raise AirflowSkipException('QC table is newer than the catalogue')
    from cctv import qc as m
    m.main()


# one task per scraper, from the registry in cctv.scrape.run_all (weather / air, OSM roads, Wikipedia, OSM places of interest,
# OSM trip generators + rail, OSM named places + walkways, Wikidata landmarks, Air4Thai station PM2.5)
SCRAPE_TASKS = ['weather_air', 'osm_roads', 'wikipedia', 'osm_pois', 'osm_context', 'osm_places', 'wikidata', 'wikidata_images', 'air4thai']


def scrape(name):
    def run():
        from cctv.scrape import run_all
        run_all.run_one(name)
    return run


def scrape_summary():
    from cctv.scrape import run_all
    run_all.write_summary()


def get_predictions(params):
    """use the student's predictions if they are on disk, otherwise download the Kaggle kernel output"""
    pred = Path(params['pred_path']) if params['pred_path'] else STUDENT_OUT / 'all_pred.parquet'
    if pred.exists():
        print('predictions found:', pred)
        return str(pred)
    status = subprocess.run(['kaggle', 'kernels', 'status', KERNEL], capture_output=True, text=True).stdout
    print(status)
    if 'COMPLETE' not in status:
        raise RuntimeError(f'{pred} not found and the Kaggle kernel is not complete yet: {status.strip()}')
    STUDENT_OUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['kaggle', 'kernels', 'output', KERNEL, '-p', str(STUDENT_OUT.parent)], check=True)
    assert pred.exists(), f'{pred} not in the kernel output'
    return str(pred)


def evaluate_model():
    from cctv import evaluate
    for name in ['eval_pred.csv', 'eval_pred_notta.csv']:
        if (STUDENT_OUT / name).exists():
            evaluate.main([str(STUDENT_OUT / name), '--name', 'student' if name == 'eval_pred.csv' else 'student_notta'])


def aggregate(params, ti):
    from cctv import aggregate as m
    args = [ti.xcom_pull(task_ids='get_predictions'), '--conf', str(params['conf']), '--model', params['model']]
    m.main(args + (['--images', params['images']] if params['images'] else []))


def validate_gold():
    """data-quality gate: the dashboard only reads a gold layer that passes these checks"""
    import duckdb
    con = duckdb.connect(str(config.GOLD / 'cctv.duckdb'), read_only=True)
    q = lambda sql: con.execute(sql).fetchone()[0]
    checks = {
        'camera_hour has rows': q('SELECT count(*) FROM camera_hour') > 0,
        'one row per camera x date x hour': q('SELECT count(*) - count(DISTINCT (camera_id, date, hour)) FROM camera_hour') == 0,
        'every camera-hour camera is in the camera table': q('SELECT count(*) FROM camera_hour WHERE camera_id NOT IN (SELECT camera_id FROM cameras)') == 0,
        'counts are non-negative': q('SELECT count(*) FROM image_counts WHERE total < 0 OR pcu < 0') == 0,
        'snapshots per hour <= 12': q('SELECT max(n_images) FROM camera_hour') <= 12,
        'hours within 06-21': q('SELECT count(*) FROM camera_hour WHERE hour < 6 OR hour > 21') == 0,
        'weather joined for >= 95% of camera-hours': q('SELECT avg((temperature_2m IS NOT NULL)::int) FROM camera_hour') >= 0.95,
        'road class known for >= 90% of cameras': q('SELECT avg((road_class IS NOT NULL)::int) FROM cameras') >= 0.9,
    }
    con.close()
    for k, ok in checks.items():
        print('PASS' if ok else 'FAIL', k)
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f'gold layer failed {len(failed)} check(s): {failed}')


def analyze(params):
    """cctv.analysis on the validated gold layer: clusters, anomalies, peak / rain effects, the scraped-data findings and the
    Insights storyline tables (cctv.context_effects, cctv.story), which read the scrape.* outputs"""
    from cctv import analysis
    analysis.main(['--include-low-coverage'] if params['images'] else [])


with DAG(
    dag_id='cctv_pipeline',
    description='Bangkok CCTV: images -> QC -> external data -> detections -> camera x hour (DuckDB)',
    start_date=datetime(2026, 8, 25),
    schedule=None,
    catchup=False,
    tags=['dsde', 'cctv'],
    params={
        'full_refresh': Param(False, type='boolean', description='re-run ingest and QC even if their outputs are up to date'),
        'pred_path': Param('', type='string', description='predictions file (default: student kernel output)'),
        'conf': Param(0.3, type='number', description='detection confidence threshold for counting'),
        'model': Param('student', type='string'),
        'images': Param('', type='string', description='only these images were predicted (csv with rel_path); empty = all usable images'),
    },
    default_args={'retries': 1},
) as dag:
    t_raw = PythonOperator(task_id='check_raw', python_callable=check_raw)
    t_ingest = PythonOperator(task_id='ingest', python_callable=ingest)
    t_qc = PythonOperator(task_id='qc', python_callable=qc, trigger_rule='none_failed')
    with TaskGroup('scrape') as g_scrape:
        scrapers = [PythonOperator(task_id=n, python_callable=scrape(n), retries=3) for n in SCRAPE_TASKS]
        t_sum = PythonOperator(task_id='summary', python_callable=scrape_summary)
        scrapers >> t_sum
    t_pred = PythonOperator(task_id='get_predictions', python_callable=get_predictions)
    t_eval = PythonOperator(task_id='evaluate_model', python_callable=evaluate_model)
    t_agg = PythonOperator(task_id='aggregate', python_callable=aggregate, trigger_rule='none_failed')
    t_val = PythonOperator(task_id='validate_gold', python_callable=validate_gold)
    t_ana = PythonOperator(task_id='analyze', python_callable=analyze)

    t_raw >> t_ingest >> t_qc
    t_raw >> g_scrape
    t_pred >> t_eval
    [t_qc, g_scrape, t_eval] >> t_agg >> t_val >> t_ana
