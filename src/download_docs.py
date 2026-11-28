import re
import time
import requests
from pathlib import Path

TITLES = [
    "Apollo 11", "Apollo 13", "Sputnik 1", "Yuri Gagarin",
    "Voyager 1", "Voyager 2", "Hubble Space Telescope",
    "James Webb Space Telescope", "International Space Station",
    "Curiosity (rover)", "Perseverance (rover)", "Skylab", "Mir",
    "Space Shuttle Columbia disaster", "Space Shuttle Challenger disaster",
    "New Horizons",
]

OUT = Path("data")
OUT.mkdir(exist_ok=True)


def fetch(title):
    """Ask Wikipedia for one article, waiting and retrying if told to slow down."""
    for attempt in range(5):
        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "redirects": 1,
                "format": "json",
            },
            headers={"User-Agent": "rag-student-project/1.0 (coursework)"},
            timeout=30,
        )
        if response.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"  Told to slow down. Waiting {wait} seconds...")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return next(iter(response.json()["query"]["pages"].values()))
    return None


for title in TITLES:
    filename = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".txt"
    path = OUT / filename
    if path.exists():
        print(f"Already have {filename}, skipping")
        continue
    page = fetch(title)
    text = page.get("extract", "") if page else ""
    if not text:
        print(f"SKIPPED (no text found): {title}")
        continue
    path.write_text(page["title"] + "\n\n" + text, encoding="utf-8")
    print(f"Saved {filename} ({len(text):,} characters)")
    time.sleep(2)  # polite pause between requests