"""
Random street-level photos from a country you choose, never repeating a photo.
Uses Mapillary (free token, no credit card).

How it works:
  1. Downloads country borders once (countries.geojson).
  2. Picks a random point inside the chosen country.
  3. Asks Mapillary for photos in a small area around that point.
  4. Skips photos outside the country or already shown (seen_images.json).
  5. Saves the photo into dataset/<Country>/<id>.jpg and logs it in
     dataset/metadata.csv (country, lat, lon, link, author, date).
  6. Shows the photo (inline in Jupyter) and opens it in your browser.

Setup:
  pip install requests shapely
  Get a free Mapillary token:
    1. Sign up at https://www.mapillary.com
    2. Open https://www.mapillary.com/dashboard/developers
    3. Register an application (any name; the URL can be http://localhost)
    4. Copy the "Client Token" (it starts with MLY|)
  On first run the script asks you to paste it and saves it in
  mapillary_token.txt next to the script.

Mapillary photos are licensed CC BY-SA 4.0: if you publish or share the
dataset, credit Mapillary and the photographer (the "creator" column).

Usage:
  python random_street_photos.py                  # asks for a country
  python random_street_photos.py --country Japan  # skip the question
  python random_street_photos.py --reset          # forget shown photos
"""

import argparse
import csv
import json
import os
import random
import sys
import webbrowser
from pathlib import Path

import requests
from shapely.geometry import Point, shape
from shapely.prepared import prep

GEOJSON_URL = "https://raw.githubusercontent.com/datasets/geo-countries/master/data/countries.geojson"
GEOJSON_FILE = Path("countries.geojson")
STATE_FILE = Path("seen_images.json")
TOKEN_FILE = Path("mapillary_token.txt")
DATASET_DIR = Path("dataset")
CSV_FILE = DATASET_DIR / "metadata.csv"
CSV_COLUMNS = ["id", "country", "lat", "lon", "file", "mapillary_url", "creator", "captured_at"]
IMAGES_URL = "https://graph.mapillary.com/images"
FIELDS = "id,geometry,computed_geometry,thumb_1024_url,is_pano,captured_at,creator"
HALF_SIZE_DEG = 0.04      # search box half-width; Mapillary limits the box size
MAX_ATTEMPTS = 300        # random points to try per photo


def load_countries():
    if not GEOJSON_FILE.exists():
        print("Downloading country borders (one time)...")
        r = requests.get(GEOJSON_URL, timeout=60)
        r.raise_for_status()
        GEOJSON_FILE.write_bytes(r.content)
    data = json.loads(GEOJSON_FILE.read_text(encoding="utf-8"))
    return data["features"]


def find_country(features, query):
    q = query.strip().lower()
    for f in features:
        p = f["properties"]
        names = {str(p.get("name", "")).lower(),
                 str(p.get("ISO3166-1-Alpha-2", "")).lower(),
                 str(p.get("ISO3166-1-Alpha-3", "")).lower()}
        if q in names:
            return p["name"], shape(f["geometry"])
    return None, None


def random_point_in(geom):
    minx, miny, maxx, maxy = geom.bounds
    while True:
        pt = Point(random.uniform(minx, maxx), random.uniform(miny, maxy))
        if geom.contains(pt):
            return pt


def get_token(cli_token):
    if cli_token:
        return cli_token
    if os.environ.get("MAPILLARY_TOKEN"):
        return os.environ["MAPILLARY_TOKEN"]
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    token = input("Paste your Mapillary token (saved to mapillary_token.txt): ").strip()
    if not token:
        sys.exit("No token given.")
    TOKEN_FILE.write_text(token, encoding="utf-8")
    return token


def images_near(pt, token, half=HALF_SIZE_DEG):
    bbox = f"{pt.x - half},{pt.y - half},{pt.x + half},{pt.y + half}"
    params = {"access_token": token, "fields": FIELDS, "bbox": bbox, "limit": 50}
    r = requests.get(IMAGES_URL, params=params, timeout=20)
    if r.status_code in (401, 403):
        sys.exit("Mapillary rejected the token. Delete mapillary_token.txt and paste a valid Client Token (starts with MLY|).")
    if r.status_code == 400:
        return None  # most likely the search box is too big
    r.raise_for_status()
    return r.json().get("data", [])


def image_point(img):
    geo = img.get("computed_geometry") or img.get("geometry")
    if not geo:
        return None
    lon, lat = geo["coordinates"]
    return Point(lon, lat)


def pick_photo(geom, prepared, seen, token):
    half = HALF_SIZE_DEG
    for _ in range(MAX_ATTEMPTS):
        pt = random_point_in(geom)
        imgs = images_near(pt, token, half)
        if imgs is None:          # box rejected: use a smaller one from now on
            half = max(half / 2, 0.002)
            continue
        random.shuffle(imgs)
        for img in imgs:
            if img["id"] in seen:
                continue
            p = image_point(img)
            if p is None or not prepared.contains(p):
                continue
            return img, p
    return None


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def save_photo(img, point, country):
    """Download the photo and log it in metadata.csv. Returns the local path or None."""
    url = img.get("thumb_1024_url")
    if not url:
        return None
    folder = DATASET_DIR / country
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{img['id']}.jpg"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    except requests.RequestException as e:
        print(f"(Could not download this photo: {e})")
        return None

    creator = (img.get("creator") or {}).get("username", "")
    captured = img.get("captured_at", "")
    new_file = not CSV_FILE.exists()
    with CSV_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_COLUMNS)
        w.writerow([img["id"], country, point.y, point.x, path.as_posix(),
                    f"https://www.mapillary.com/app/?pKey={img['id']}&focus=photo",
                    creator, captured])
    return path


def show(img, point):
    viewer = f"https://www.mapillary.com/app/?pKey={img['id']}&focus=photo"
    print(f"{point.y:.5f}, {point.x:.5f}")
    print(viewer)  # click this if the browser doesn't open by itself
    try:  # inline preview when running in Jupyter
        from IPython.display import Image, display
        if img.get("thumb_1024_url"):
            display(Image(url=img["thumb_1024_url"], width=700))
    except Exception:
        pass
    webbrowser.open(viewer)


def run(country_arg, token_arg):
    token = get_token(token_arg)
    features = load_countries()
    state = load_state()

    query = country_arg or input("Country: ")
    while True:
        name, geom = find_country(features, query)
        if geom is not None:
            break
        query = input("Country not found, try again (q to quit): ")
        if query.lower() == "q":
            return

    prepared = prep(geom)
    seen = set(state.get(name, []))
    print(f"\nCountry: {name}  (Enter = next photo, c = change country, q = quit)")

    while True:
        found = pick_photo(geom, prepared, seen, token)
        if not found:
            print("Couldn't find a new photo (coverage may be sparse or all photos used).")
            return
        img, point = found
        seen.add(img["id"])
        state[name] = sorted(seen)
        save_state(state)

        saved = save_photo(img, point, name)
        if saved is None:
            continue  # download failed, try another photo

        print(f"\n#{len(seen)}  saved: {saved}")
        show(img, point)

        cmd = input("> ").strip().lower()
        if cmd == "q":
            return
        if cmd == "c":
            return run(None, token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", help="country name or ISO code, e.g. Japan or JP")
    parser.add_argument("--token", help="Mapillary token (optional, otherwise mapillary_token.txt is used)")
    parser.add_argument("--reset", action="store_true")
    args, _ = parser.parse_known_args()  # ignores extra args Jupyter adds

    if args.reset:
        STATE_FILE.unlink(missing_ok=True)
        print("History cleared.")
        return
    run(args.country, args.token)


if __name__ == "__main__":
    main()