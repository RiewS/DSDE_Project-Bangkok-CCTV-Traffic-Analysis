"""Source 5 - Air4Thai (Pollution Control Department) station PM2.5, Bangkok, hourly.

  python -m cctv.scrape.air4thai [--start 2026-09-01 --end 2026-10-31]
     -> data/silver/external/air4thai_stations.parquet, air4thai_pm25_hourly.parquet

Station-measured PM2.5 (79 Bangkok stations) instead of the coarse CAMS model grid (5 cells over the cameras).
The public history API only serves data from 2026-09-01, after the CCTV week (25-31 Aug), so this describes the
*typical* air near each camera in the following two months, not the air during the CCTV week.
"""
import argparse
import sys
from pathlib import Path

import certifi
import pandas as pd

from cctv.scrape.common import RAW_EXT, SILVER_EXT, cached_get

# air4thai.pcd.go.th does not send its Let's Encrypt intermediates (YR1 -> Root YR, cross-signed by ISRG Root X1), so certifi alone
# cannot build the chain. We add the two public intermediates (certs/letsencrypt_yr_intermediates.pem) to certifi's bundle:
# the chain must still end at ISRG Root X1, so verification stays fully on, on Windows and in the Linux Airflow image alike.
INTERMEDIATES = Path(__file__).with_name('certs') / 'letsencrypt_yr_intermediates.pem'


def ca_bundle():
    out = RAW_EXT / 'air4thai' / 'ca_bundle.pem'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(Path(certifi.where()).read_text(encoding='utf-8') + '\n' + INTERMEDIATES.read_text(encoding='utf-8'), encoding='utf-8')
    return str(out)


LIST_URL = 'https://air4thai.pcd.go.th/services/getNewAQI_JSON.php'
HIST_URL = 'https://air4thai.pcd.go.th/forweb/getHistoryData.php'


def stations():
    s = pd.DataFrame(cached_get('air4thai', LIST_URL, verify=ca_bundle())['stations'])
    s = s[s.areaEN.str.contains('Bangkok', na=False)].copy()
    s['lat'], s['lon'] = s.lat.astype(float), s.long.astype(float)
    return s[['stationID', 'nameEN', 'nameTH', 'areaEN', 'stationType', 'lat', 'lon']].reset_index(drop=True)


def history(station_id, start, end):
    res = cached_get('air4thai', HIST_URL, params={'stationID': station_id, 'param': 'PM25', 'type': 'hr', 'sdate': start, 'edate': end, 'stime': '00', 'etime': '23'}, sleep=1.0, timeout=120, verify=ca_bundle())
    rows = [r for st in res.get('stations', []) for r in st.get('data', [])]
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d['stationID'] = station_id
    d['ts'] = pd.to_datetime(d.DATETIMEDATA)
    d['pm25'] = pd.to_numeric(d.PM25, errors='coerce')
    return d[['stationID', 'ts', 'pm25']]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2026-09-01')
    ap.add_argument('--end', default='2026-10-31')
    a = ap.parse_args(argv)
    st = stations()
    hist = pd.concat([history(i, a.start, a.end) for i in st.stationID], ignore_index=True)
    st.to_parquet(SILVER_EXT / 'air4thai_stations.parquet', index=False)
    hist.to_parquet(SILVER_EXT / 'air4thai_pm25_hourly.parquet', index=False)
    cov = hist.groupby('stationID').pm25.apply(lambda s: s.notna().mean())
    print(f'{len(st)} Bangkok stations, {len(hist):,} hourly rows {a.start}..{a.end}; stations with >= 50% hours: {int((cov >= .5).sum())}')
    print(hist.groupby('stationID').pm25.mean().describe().round(1).to_string())


if __name__ == '__main__':
    sys.exit(main())
