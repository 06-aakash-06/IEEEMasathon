"""
scripts/parse_hurdat2.py - Downloads NOAA's HURDAT2 Atlantic basin best-track database and
extracts a single storm's track into data/harvey_hurdat2_track.csv (used by
src/intelligence/storm_context.py for the "NOAA HURDAT2" map overlay).

Source: https://www.nhc.noaa.gov/data/hurdat/ (public domain, NOAA National Hurricane Center)
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HURDAT2_URL = "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2024-040425.txt"


def parse_storm(raw_lines, storm_id: str):
    rows = []
    capture = False
    for line in raw_lines:
        parts = [p.strip() for p in line.strip().split(',')]
        if not parts or not parts[0]:
            continue
        if parts[0].startswith("AL") and len(parts[0]) == 8 and parts[0][2:].isdigit():
            capture = (parts[0] == storm_id)
            continue
        if not capture or len(parts) < 8:
            continue

        date, time, _record_id, status, lat_s, lon_s, wind, pressure = parts[:8]
        lat = float(lat_s[:-1]) * (1 if lat_s.endswith('N') else -1)
        lon = float(lon_s[:-1]) * (-1 if lon_s.endswith('W') else 1)
        r34 = parts[8:12] if len(parts) >= 12 else ['-999'] * 4
        r50 = parts[12:16] if len(parts) >= 16 else ['-999'] * 4
        r64 = parts[16:20] if len(parts) >= 20 else ['-999'] * 4
        rows.append({
            'date': date, 'time': time.zfill(4), 'status': status,
            'lat': lat, 'lon': lon, 'wind_kt': int(wind), 'pressure_mb': int(pressure),
            'r34_ne_nm': int(r34[0]), 'r34_se_nm': int(r34[1]), 'r34_sw_nm': int(r34[2]), 'r34_nw_nm': int(r34[3]),
            'r50_ne_nm': int(r50[0]), 'r50_se_nm': int(r50[1]), 'r50_sw_nm': int(r50[2]), 'r50_nw_nm': int(r50[3]),
            'r64_ne_nm': int(r64[0]), 'r64_se_nm': int(r64[1]), 'r64_sw_nm': int(r64[2]), 'r64_nw_nm': int(r64[3]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Extract one storm's track from NOAA HURDAT2.")
    parser.add_argument("--storm_id", type=str, default="AL092017", help="HURDAT2 storm id (Harvey 2017 = AL092017)")
    parser.add_argument("--output", type=str, default="data/harvey_hurdat2_track.csv")
    parser.add_argument("--source_file", type=str, default=None, help="Local HURDAT2 file (skips download if given)")
    args = parser.parse_args()

    if args.source_file:
        with open(args.source_file) as f:
            lines = f.readlines()
    else:
        print(f"Downloading HURDAT2 from {HURDAT2_URL} (a few MB, may take a while on slow connections)...")
        with urllib.request.urlopen(HURDAT2_URL, timeout=120) as resp:
            lines = resp.read().decode('utf-8').splitlines()

    rows = parse_storm(lines, args.storm_id)
    if not rows:
        print(f"❌ No track points found for storm_id={args.storm_id}")
        sys.exit(1)

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Wrote {len(rows)} track points for {args.storm_id} to {out_path}")


if __name__ == "__main__":
    main()
