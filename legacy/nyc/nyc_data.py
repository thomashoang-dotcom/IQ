"""Build and load a frozen 2024 NYC Department of Finance parcel-sale catalog."""
import argparse
from collections import Counter
import csv
from datetime import date
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np


DIRECTORY = Path(__file__).resolve().parent
SNAPSHOT = DIRECTORY / 'nyc_sales_2024.csv.gz'
PROVENANCE = DIRECTORY / 'nyc_sales_2024_provenance.json'
SOURCE_PAGE = 'https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page'
URL_BASE = 'https://www.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_'
SOURCES = {
    'manhattan': (1, 'ad56ec6e2139cd6b3873b296ea78af41f88448cdac844aabcfb9fdbe711981db'),
    'bronx': (2, '4b41940de31648afd59e6e420f83e5b00f29a520745922586b0f29a780703806'),
    'brooklyn': (3, '89dcea93331548d7798e2b57808633e581a5cc6e20a9ccac2c14ed0e79c70ab4'),
    'queens': (4, '2a4dd2e74b663a5326463a1caa60b69c8a88164600e2c62f2992121a61a128b4'),
    'staten_island': (5, '714771206bed91540cfa71141cd04603b08ab7267955885676a8cf5b0bcc934f'),
}
RAW_NAMES = ('sale_price_usd', 'gross_sq_ft', 'land_sq_ft', 'year_built')
FEATURE_NAMES = ('sale_affordability', 'gross_floor_area', 'land_area', 'building_recency')
ROW_COUNT = 17167
CSV_SHA = 'd182014e8ae86c93f0e52bec3e9c083f9791718febc8c58348e74d69905c93c6'


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def numeric(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def read_workbook(data, borough_code):
    import openpyxl  # Rebuild dependency only. Offline catalog loading needs NumPy.

    workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    counts = Counter()
    candidates = []
    try:
        rows = workbook.active.values
        header = None
        for row in rows:
            if row[0] == 'BOROUGH':
                header = [re.sub(r'\s+', ' ', str(v)).strip() for v in row]
                break
        fields = ('BOROUGH', 'BUILDING CLASS CATEGORY', 'BLOCK', 'LOT', 'RESIDENTIAL UNITS',
                  'COMMERCIAL UNITS', 'LAND SQUARE FEET', 'GROSS SQUARE FEET', 'YEAR BUILT', 'SALE PRICE', 'SALE DATE')
        if header is None or not set(fields).issubset(header):
            raise ValueError('Could not identify mandatory sale columns')
        indices = [header.index(key) for key in fields]
        for row in rows:
            boro, category, block, lot, units, commercial, land, gross, year, price, sold = (row[i] for i in indices)
            if not isinstance(sold, date) or sold.year != 2024:
                continue
            counts['sales_dated_2024'] += 1
            category = str(category).strip()[:2]
            if category not in ('01', '02', '03'):
                continue
            counts['one_to_three_family_class'] += 1
            if not (numeric(commercial) == 0 and 1 <= numeric(units) <= 3):
                continue
            counts['unit_counts_eligible'] += 1
            land, gross, year, price = map(numeric, (land, gross, year, price))
            if not (land > 0 and gross > 0 and 1600 <= year <= 2024):
                continue
            counts['area_and_year_eligible'] += 1
            if not price >= 100_000:
                continue
            counts['price_eligible_before_repeat_removal'] += 1
            if numeric(boro) != borough_code or not (numeric(block).is_integer() and 0 < int(block) <= 99999 and
                                                     numeric(lot).is_integer() and 0 < int(lot) <= 9999):
                raise ValueError('Invalid identifier in pinned eligible data')
            identifier = f'{borough_code}{int(block):05d}{int(lot):04d}'
            candidates.append((identifier, (price, gross, land, year), category))
    finally:
        workbook.close()
    frequency = Counter(identifier for identifier, _, _ in candidates)
    unique = [(identifier, values, category) for identifier, values, category in candidates if frequency[identifier] == 1]
    counts['distinct_eligible_parcels_before_repeat_removal'] = len(frequency)
    counts['excluded_repeat_parcels'] = sum(n > 1 for n in frequency.values())
    counts['excluded_rows_on_repeat_parcels'] = sum(n for n in frequency.values() if n > 1)
    counts['retained_single_sale_parcels'] = len(unique)
    return unique, counts


def build(raw_directory, output, *, fetch=False):
    raw_directory, output = Path(raw_directory), Path(output)
    raw_directory.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    combined, files, totals = [], {}, Counter()
    for borough, (code, expected) in SOURCES.items():
        path = raw_directory / f'{borough}.xlsx'
        url = URL_BASE + borough + '.xlsx'
        if not path.exists() and fetch:
            request = Request(url, headers={'User-Agent': 'NYC sales public research catalog build/1.0'})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            if hash_bytes(data) != expected:
                raise ValueError(f'Downloaded source digest differs from frozen identity for {borough}')
            path.write_bytes(data)
        data = path.read_bytes()
        if hash_bytes(data) != expected:
            raise ValueError(f'Unexpected source digest for {borough}: {path}')
        unique, counts = read_workbook(data, code)
        combined.extend(unique)
        totals.update(counts)
        files[borough] = dict(code=code, url=url, sha256=expected, bytes=len(data), counts=dict(counts))
    combined.sort(key=lambda entry: entry[0])
    if len(combined) != ROW_COUNT or len({entry[0] for entry in combined}) != ROW_COUNT:
        raise ValueError('Catalog count or parcel uniqueness does not match the frozen population')
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(('parcel_id', *RAW_NAMES))
    for identifier, values, _ in combined:
        writer.writerow((identifier, *(format(number, '.17g') for number in values)))
    raw = buffer.getvalue().encode('ascii')
    if hash_bytes(raw) != CSV_SHA:
        raise ValueError('Regenerated catalog differs from the frozen catalog')
    snapshot = output / SNAPSHOT.name
    # mtime=0 and an empty embedded filename prevent path and run date from changing the bytes.
    with snapshot.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as compressed:
        compressed.write(raw)
    data = np.asarray([r[1] for r in combined])
    manifest = dict(source='NYC Department of Finance, 2024 annualized sales, five borough workbooks',
        landing_page=SOURCE_PAGE, files=files, counts=dict(totals),
        categories_retained=dict(sorted(Counter(r[2] for r in combined).items())),
        catalog_order='ascending fixed-width borough-block-lot (1+5+4 digits)',
        raw_columns=['parcel_id', *RAW_NAMES], raw_distinct_feature_vectors=len({r[1] for r in combined}),
        raw_ranges={name:[float(data[:,j].min()),float(data[:,j].max())] for j,name in enumerate(RAW_NAMES)},
        public_feature_names=list(FEATURE_NAMES), directions=['lower','higher','higher','higher'],
        normalization='population mid-distribution (strictly below + half equal) / N, complemented for price',
        sampling='ascending lexicographic SHA-256 digest of UTF-8 IQ-NYC-2024|seed|BBL, then ascending BBL',
        score_tie_break='descending score then ascending BBL for ranked output; equal values keep equal observed features',
        uncompressed_csv_sha256=hash_bytes(raw), gzip_sha256=hash_bytes(snapshot.read_bytes()),
        counts_semantics='sequential cumulative row counts; repeated parcels are detected after all transaction filters',
        raw_filename_note='raw cache uses borough.xlsx; source downloads use 2024_borough.xlsx')
    (output / PROVENANCE.name).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def read_snapshot(snapshot=None):
    path = Path(snapshot) if snapshot is not None else SNAPSHOT
    with gzip.open(path, 'rb') as stream:
        payload = stream.read()
    if hash_bytes(payload) != CSV_SHA:
        raise ValueError('Frozen CSV checksum mismatch')
    reader = csv.reader(io.StringIO(payload.decode('ascii')))
    if tuple(next(reader)) != ('parcel_id', *RAW_NAMES):
        raise ValueError('Unexpected catalog schema')
    ids, values = [], []
    for identifier, *fields in reader:
        ids.append(identifier)
        values.append(fields)
    if len(ids) != ROW_COUNT or ids != sorted(set(ids)):
        raise ValueError('Frozen snapshot has wrong parcel count, duplicate identifiers or order')
    return np.asarray(values, dtype=np.float64), ids


def load_catalog(n=None, seed=202412, *, snapshot=None):
    """Return (benefit features, parcel IDs, feature names). Prefixes are nested within seed."""
    raw, ids = read_snapshot(snapshot)
    total = len(ids)
    if n is None:
        n = total
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= total:
        raise ValueError(f'n must be an integer from 1 to {total}')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError('seed must be an integer')
    features = np.empty_like(raw)
    for j, column in enumerate(raw.T):
        ordered = np.sort(column)
        below = np.searchsorted(ordered, column, side='left')
        through = np.searchsorted(ordered, column, side='right')
        features[:,j] = (below + through) / (2.0 * total)
    features[:,0] = 1.0 - features[:,0]
    def perm_key(index):
        token = f'IQ-NYC-2024|{int(seed)}|{ids[index]}'.encode('ascii')
        return hashlib.sha256(token).digest(), ids[index]
    selected = sorted(range(total), key=perm_key)[:n]
    return features[selected], [ids[index] for index in selected], FEATURE_NAMES


def score_order(scores, ids):
    """Sort descending finite scores; exact numerical ties are ordered by ascending parcel ID."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(ids),) or not np.isfinite(scores).all():
        raise ValueError('Expected a finite score vector aligned with ids')
    return np.lexsort((np.asarray(ids), -scores))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    rebuild = commands.add_parser('rebuild', help='Verify five source workbooks and regenerate the snapshot and provenance')
    rebuild.add_argument('--raw-dir', required=True, type=Path)
    rebuild.add_argument('--out', default=DIRECTORY, type=Path)
    rebuild.add_argument('--fetch', action='store_true', help='Download absent source workbooks from their pinned city URLs')
    inspect = commands.add_parser('inspect', help='Check the frozen snapshot without network or workbook dependencies')
    inspect.add_argument('--snapshot', type=Path, default=SNAPSHOT)
    inspect.add_argument('--n', type=int, default=500)
    inspect.add_argument('--seed', type=int, default=202412)
    args = parser.parse_args()
    if args.command == 'rebuild':
        print(json.dumps(build(args.raw_dir, args.out, fetch=args.fetch)['counts'], indent=2))
    else:
        X, ids, names = load_catalog(args.n, args.seed, snapshot=args.snapshot)
        print(json.dumps(dict(shape=X.shape, names=names, first_five_ids=ids[:5], min=X.min(), max=X.max()), indent=2))
