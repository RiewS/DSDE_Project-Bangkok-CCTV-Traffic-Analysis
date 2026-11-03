"""Source 3 - Wikipedia: districts of Bangkok (HTML table scraping).

  python -m cctv.scrape.wikipedia_districts   -> data/silver/external/bangkok_districts.parquet

Scrapes https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok (name, Thai name, postal code, population,
number of subdistricts, district centre coordinates)
so traffic per camera can be related to how densely populated its district is.
"""
import io
import re
import sys

import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get

URL = 'https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok'


def norm(name: str) -> str:
    """'Phra Nakhon District' / 'Khet Phra Nakhon' -> 'phra nakhon' (for joining with Nominatim names)."""
    n = str(name).lower()
    n = re.sub(r'\b(district|khet)\b', '', n)
    return re.sub(r'[^a-z ]', '', n).strip()


def parse(html: str) -> pd.DataFrame:
    tables = pd.read_html(io.StringIO(html))
    flat = lambda c: re.sub(r'[^a-z]', '', str(c).lower())          # 'Popu- lation' -> 'population'
    t = next(t for t in tables if any('population' in flat(c) for c in t.columns) and len(t) >= 45)
    col = lambda key: next((c for c in t.columns if key in flat(c)), None)
    num = lambda c: pd.to_numeric(t[c].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce') if c else None
    out = pd.DataFrame({'district_en': t[col('district')].astype(str).str.replace(r'\[.*?\]', '', regex=True).str.strip(),
                        'population': num(col('population'))})
    for name, key in [('district_th', 'thainame'), ('postal_code', 'postalcode')]:
        if col(key) is not None:
            out[name] = t[col(key)].astype(str)
    for name, key in [('n_subdistricts', 'numberofsubdistricts'), ('district_lat', 'latitude'), ('district_lon', 'longitude'), ('area_km2', 'area')]:
        if col(key) is not None:
            out[name] = num(col(key))
    out = out[out.population > 0].copy()
    if 'area_km2' in out:
        out['density_per_km2'] = (out.population / out.area_km2).round(0)
    out['district_key'] = out.district_en.map(norm)
    return out.reset_index(drop=True)


def main():
    html = cached_get('wikipedia', URL, as_json=False)
    df = parse(html)
    df.to_parquet(SILVER_EXT / 'bangkok_districts.parquet', index=False)
    print(f'districts: {len(df)} | population total {df.population.sum():,.0f} | columns: {list(df.columns)}')
    print(df.nlargest(3, 'population')[['district_en', 'population']].values.tolist())


if __name__ == '__main__':
    sys.exit(main())
