"""
PakWheels Used Car Listings Scraper
====================================
Scrapes used-car listings from https://www.pakwheels.com/used-cars
and saves the raw data to data/raw_listings.csv.

Usage:
    python scraper/pakwheels_scraper.py

The scraper collects the following fields per listing:
    title, price_raw, year_raw, mileage_raw, fuel_type,
    transmission, engine_raw, city_raw, assembly

Polite scraping:
    - Random delay of 2-4 seconds between requests
    - Custom User-Agent header
    - Stops after MAX_PAGES pages or TARGET_LISTINGS listings
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import os
import logging

# ── Configuration ────────────────────────────────────────────────────────────
BASE_URL      = "https://www.pakwheels.com/used-cars/search/-/"
TARGET_LISTINGS = 5500          # stop once we have this many raw rows
MAX_PAGES       = 300           # hard upper limit on pages to visit
DELAY_MIN       = 2.0           # seconds – minimum pause between requests
DELAY_MAX       = 4.0           # seconds – maximum pause between requests
OUTPUT_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "raw_listings.csv")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_page(url: str) -> BeautifulSoup | None:
    """Fetch a URL and return a BeautifulSoup object, or None on failure."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        if response.status_code == 200:
            return BeautifulSoup(response.text, "lxml")
        else:
            log.warning("HTTP %s for %s", response.status_code, url)
            return None
    except requests.RequestException as exc:
        log.error("Request failed: %s", exc)
        return None


def parse_listings(soup: BeautifulSoup) -> list[dict]:
    """
    Extract all car listings from a single search-results page.
    Returns a list of dicts, one per listing.
    """
    listings = []

    # Each car card sits inside <li class="classified-listing">
    cards = soup.find_all("li", class_="classified-listing")

    for card in cards:
        try:
            record = {}

            # ── Title (make + model + year) ──────────────────────────────
            title_tag = card.find("a", class_="car-name ad-detail-path")
            if title_tag is None:
                title_tag = card.find("h3", class_="car-name")
            title_text = title_tag.get_text(strip=True) if title_tag else ""
            record["title"] = title_text

            # ── Price ────────────────────────────────────────────────────
            price_tag = card.find("div", class_="price-details")
            if price_tag is None:
                price_tag = card.find("strong", class_="price-figure")
            record["price_raw"] = price_tag.get_text(strip=True) if price_tag else ""

            # ── Key specs (year, mileage, engine, transmission, fuel) ────
            # PakWheels lists specs as <ul class="list-unstyled">
            specs_ul = card.find("ul", class_="list-unstyled")
            specs = []
            if specs_ul:
                specs = [li.get_text(strip=True) for li in specs_ul.find_all("li")]

            record["year_raw"]         = specs[0] if len(specs) > 0 else ""
            record["mileage_raw"]      = specs[1] if len(specs) > 1 else ""
            record["fuel_type"]        = specs[2] if len(specs) > 2 else ""
            record["transmission"]     = specs[3] if len(specs) > 3 else ""
            record["engine_raw"]       = specs[4] if len(specs) > 4 else ""

            # ── Location / City ──────────────────────────────────────────
            location_tag = card.find("div", class_="search-vehicle-info-2")
            if location_tag is None:
                location_tag = card.find("span", class_="city")
            record["city_raw"] = location_tag.get_text(strip=True) if location_tag else ""

            # ── Assembly (local / imported) ──────────────────────────────
            assembly_tag = card.find("span", string=lambda t: t and
                                     ("Local" in t or "Imported" in t))
            record["assembly"] = assembly_tag.get_text(strip=True) if assembly_tag else ""

            listings.append(record)

        except Exception as exc:
            log.debug("Skipped a card due to: %s", exc)
            continue

    return listings


def build_page_url(page_number: int) -> str:
    """Return the PakWheels search URL for a given page number."""
    if page_number == 1:
        return BASE_URL
    return f"{BASE_URL}?page={page_number}"


# ── Main scraping loop ────────────────────────────────────────────────────────

def scrape(target: int = TARGET_LISTINGS, max_pages: int = MAX_PAGES) -> pd.DataFrame:
    """
    Scrape PakWheels listings until `target` rows are collected
    or `max_pages` pages have been visited.
    Returns a raw DataFrame.
    """
    all_records: list[dict] = []
    page = 1

    log.info("Starting scrape – target %d listings, max %d pages", target, max_pages)

    while len(all_records) < target and page <= max_pages:
        url = build_page_url(page)
        log.info("Page %d – fetching %s", page, url)

        soup = get_page(url)
        if soup is None:
            log.warning("No soup for page %d – stopping.", page)
            break

        records = parse_listings(soup)
        if not records:
            log.info("No listings found on page %d – likely last page.", page)
            break

        all_records.extend(records)
        log.info("  +%d listings  (total so far: %d)", len(records), len(all_records))

        page += 1
        time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))

    log.info("Scraping complete. Total raw records: %d", len(all_records))
    return pd.DataFrame(all_records)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_raw = scrape()

    if df_raw.empty:
        log.error(
            "No data collected. PakWheels may have blocked the scraper.\n"
            "Please use the backup CSV from GitHub:\n"
            "  https://github.com/mahadkhaliq/used_car_price_prediction_linear_regression\n"
            "Download it and place it in the data/ folder as raw_listings.csv"
        )
    else:
        os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
        df_raw.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        log.info("Saved raw data to %s  (%d rows)", OUTPUT_PATH, len(df_raw))
        print(df_raw.head())
