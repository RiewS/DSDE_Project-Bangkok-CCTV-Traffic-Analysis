"""Shared helpers for the scrapers: polite HTTP with retries and a raw-response cache.

Every response is stored under data/raw/external/<source>/ so that the pipeline can be re-run offline and
the exact scraped content is kept as evidence.
"""
import hashlib
import json
import time
from pathlib import Path

import requests

from cctv import config

USER_AGENT = 'dsde-cctv-project/1.0 (Chulalongkorn University student project, 2110531)'
RAW_EXT = config.RAW / 'external'
SILVER_EXT = config.SILVER / 'external'
SILVER_EXT.mkdir(parents=True, exist_ok=True)


def cached_get(source: str, url: str, params: dict | None = None, method: str = 'GET', data: dict | None = None,
               as_json: bool = True, sleep: float = 0.0, retries: int = 4, timeout: int = 90, verify=True):
    """GET/POST with a file cache keyed by the request; returns parsed JSON (or text). `verify` = True or a CA-bundle path (never False)."""
    key = hashlib.sha1(json.dumps([method, url, params, data], sort_keys=True).encode()).hexdigest()[:16]
    folder = RAW_EXT / source
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{key}.{"json" if as_json else "txt"}'
    if path.exists():
        text = path.read_text(encoding='utf-8')
        return json.loads(text) if as_json else text
    last = None
    for attempt in range(retries):
        try:
            r = requests.request(method, url, params=params, data=data, timeout=timeout, verify=verify,
                                 headers={'User-Agent': USER_AGENT, 'Accept': 'application/json' if as_json else '*/*'})
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f'{r.status_code}', response=r)
            r.raise_for_status()
            text = r.text
            if as_json:
                json.loads(text)  # validate before caching
            path.write_text(text, encoding='utf-8')
            (folder / f'{key}.meta.json').write_text(json.dumps({'url': r.url, 'method': method, 'data': data,
                                                                 'fetched_at': time.strftime('%Y-%m-%d %H:%M:%S')}), encoding='utf-8')
            if sleep:
                time.sleep(sleep)
            return json.loads(text) if as_json else text
        except (requests.RequestException, ValueError) as e:
            last = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f'{source}: request failed after {retries} attempts: {last}')


def load_cameras():
    import pandas as pd
    return pd.read_parquet(config.BRONZE / 'cameras.parquet')
