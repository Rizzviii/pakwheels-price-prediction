"""
Data Cleaning and Wrangling
============================
Reads  : data/raw_listings.csv   (output of pakwheels_scraper.py)
Writes : data/cleaned_listings.csv

Cleaning steps (documented as required by the proposal):
  1.  Parse price from PKR text (lakh / crore / plain number)
  2.  Parse mileage to integer km
  3.  Parse engine capacity to integer cc
  4.  Parse model year to integer
  5.  Extract make and model from title
  6.  Standardise transmission, fuel_type, assembly
  7.  Clean city names
  8.  Remove duplicates
  9.  Drop rows with missing critical fields (price, year, mileage)
  10. Remove extreme outliers (price, mileage)
  11. Report record counts removed at each step
"""

import pandas as pd
import numpy as np
import re
import os
import logging

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

RAW_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "raw_listings.csv")
CLEAN_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "cleaned_listings.csv")
CURRENT_YEAR = 2026


# ── Price parser ──────────────────────────────────────────────────────────────

def parse_price(text: str) -> float | None:
    """
    Convert PakWheels price text to a plain PKR float.
    Handles:  '45 Lakh'  '1.2 Crore'  'PKR 2,500,000'  '25,00,000'
    """
    if pd.isna(text) or str(text).strip() == "":
        return np.nan
    text = str(text).replace(",", "").strip()

    # Crore
    m = re.search(r"([\d.]+)\s*crore", text, re.IGNORECASE)
    if m:
        return float(m.group(1)) * 1e7

    # Lakh / Lacs / Lac
    m = re.search(r"([\d.]+)\s*la[ckh]+s?", text, re.IGNORECASE)
    if m:
        return float(m.group(1)) * 1e5

    # Plain number (may start with PKR)
    m = re.search(r"[\d]+\.?[\d]*", text.replace("PKR", ""))
    if m:
        return float(m.group())

    return np.nan


# ── Mileage parser ────────────────────────────────────────────────────────────

def parse_mileage(text: str) -> float | None:
    """Convert mileage text to integer km.  '45,000 km' → 45000"""
    if pd.isna(text) or str(text).strip() in ("", "N/A", "0"):
        return np.nan
    text = str(text).replace(",", "")
    m = re.search(r"(\d+)", text)
    return float(m.group(1)) if m else np.nan


# ── Engine parser ─────────────────────────────────────────────────────────────

def parse_engine(text: str) -> float | None:
    """Convert engine text to integer cc.  '1300 cc' → 1300"""
    if pd.isna(text) or str(text).strip() == "":
        return np.nan
    text = str(text).replace(",", "")
    m = re.search(r"(\d+)", text)
    return float(m.group(1)) if m else np.nan


# ── Year parser ───────────────────────────────────────────────────────────────

def parse_year(text: str) -> float | None:
    """Extract 4-digit year.  '2019' or '2019 Model' → 2019"""
    if pd.isna(text) or str(text).strip() == "":
        return np.nan
    m = re.search(r"(19|20)\d{2}", str(text))
    return float(m.group()) if m else np.nan


# ── Make / Model extractor ────────────────────────────────────────────────────

KNOWN_MAKES = [
    "Toyota", "Suzuki", "Honda", "Daihatsu", "Nissan", "Mitsubishi",
    "Hyundai", "Kia", "Mercedes", "BMW", "Audi", "Volkswagen", "Ford",
    "Chevrolet", "Changan", "MG", "Haval", "Prince", "United", "Regal",
    "FAW", "DFSK", "Proton", "Isuzu", "Mazda", "Subaru", "Peugeot",
]

def extract_make(title: str) -> str:
    """Return the make from the listing title."""
    title = str(title)
    for make in KNOWN_MAKES:
        if make.lower() in title.lower():
            return make
    # Fallback: first word
    return title.split()[0] if title.strip() else "Unknown"


def extract_model(title: str, make: str) -> str:
    """
    Extract clean model name from listing title.
    e.g. 'Honda City  2019 1.3 i-VTEC Prosmatec for Sale' → 'City'
    e.g. 'Suzuki Mehran  2008 VXR for Sale'              → 'Mehran'
    """
    title = str(title).strip()

    # Remove make name (case-insensitive)
    model_part = re.sub(re.escape(make), "", title, flags=re.IGNORECASE).strip()

    # Remove 'for Sale' and everything after it (including rating scores like 9.2/10)
    model_part = re.sub(r"\s+for\s+sale.*$", "", model_part, flags=re.IGNORECASE).strip()

    # Remove standalone year (4-digit number)
    model_part = re.sub(r"\b(19|20)\d{2}\b", "", model_part).strip()

    # Remove variant/trim details — keep only the first 1-2 meaningful words
    # Split on whitespace and take the first token that looks like a model name
    # (not a number, not a spec like '1.3' or 'i-VTEC')
    tokens = model_part.split()
    model_tokens = []
    for tok in tokens:
        # Stop at tokens that look like engine specs, trim codes or ratings
        if re.match(r"^[\d]+[./][\d]+$", tok):   # e.g. 1.3, 9.2/10
            break
        if re.match(r"^[A-Z]{2,}-", tok):         # e.g. i-VTEC, CVT-i
            break
        if tok.upper() in ("VXR", "VXL", "AGS", "CVT", "AWD", "GLI",
                            "EX", "GX", "STD", "DLX", "PRO", "ORIEL",
                            "ASPIRE", "PROSMATEC", "HYBRID", "BLACK",
                            "EDITION", "GENERATION", "GEN", "5TH",
                            "CUSTOM", "HIGHWAY", "STAR", "SMILE"):
            break
        model_tokens.append(tok)
        if len(model_tokens) == 2:   # max 2 words for model name
            break

    model_name = " ".join(model_tokens).strip()

    # Remove any leftover punctuation or extra spaces
    model_name = re.sub(r"[^\w\s]", "", model_name).strip()

    return model_name if model_name else "Unknown"


# ── Standardisers ─────────────────────────────────────────────────────────────

def standardise_transmission(text: str) -> str:
    text = str(text).lower()
    if "auto" in text:
        return "Automatic"
    if "manual" in text or "man" in text:
        return "Manual"
    return "Unknown"


def standardise_fuel(text: str) -> str:
    text = str(text).lower()
    if "petrol" in text or "gasoline" in text:
        return "Petrol"
    if "diesel" in text:
        return "Diesel"
    if "hybrid" in text:
        return "Hybrid"
    if "electric" in text or "ev" in text:
        return "Electric"
    if "cng" in text:
        return "CNG"
    if "lpg" in text:
        return "LPG"
    return "Other"


def standardise_assembly(text: str) -> str:
    text = str(text).lower()
    if "local" in text:
        return "Local"
    if "import" in text:
        return "Imported"
    return "Unknown"


def clean_city(text: str) -> str:
    """Remove extra info and return a clean city name."""
    text = str(text).strip()
    # Sometimes contains 'Registered in X' or 'City: X'
    for prefix in ["Registered in", "City:", "city:"]:
        text = text.replace(prefix, "").strip()
    # Take only the last word if it looks like 'Lahore, Punjab'
    if "," in text:
        text = text.split(",")[0].strip()
    return text if text else "Unknown"


# ── Main cleaning pipeline ────────────────────────────────────────────────────

def clean(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH) -> pd.DataFrame:
    log.info("Reading raw data from %s", raw_path)
    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    report = {}
    report["0_raw"] = len(df)
    log.info("Raw records: %d", len(df))

    # ── Step 0: Split the combined fuel_type field ───────────────────────────
    # The scraper packed fuel, engine and transmission into one field like:
    # "Petrol . 1300 cc . Automatic"
    # We split on ' . ' and assign each part correctly.
    def split_combined_specs(row):
        raw = str(row.get("fuel_type", "") or "")
        parts = [p.strip() for p in raw.split(".")]

        # Fuel type is the first part
        fuel = parts[0] if len(parts) > 0 else ""

        # Engine cc — look for a part containing 'cc' or a pure number
        engine = ""
        for p in parts[1:]:
            if "cc" in p.lower() or re.match(r"^\d+$", p.strip()):
                engine = p
                break

        # Transmission — look for 'automatic' or 'manual'
        trans = ""
        for p in parts:
            if "automatic" in p.lower() or "manual" in p.lower():
                trans = p
                break

        return pd.Series({"fuel_type_clean": fuel,
                          "engine_raw_clean": engine,
                          "transmission_clean": trans})

    split_df = df.apply(split_combined_specs, axis=1)
    df["fuel_type_clean"]     = split_df["fuel_type_clean"]
    df["engine_raw_clean"]    = split_df["engine_raw_clean"]
    df["transmission_clean"]  = split_df["transmission_clean"]
    log.info("Split combined specs field into fuel, engine, transmission.")

    # ── Step 1: Parse numeric fields ─────────────────────────────────────────
    df["price_pkr"]  = df["price_raw"].apply(parse_price)
    df["mileage_km"] = df["mileage_raw"].apply(parse_mileage)
    df["model_year"] = df["year_raw"].apply(parse_year)

    # Engine: use engine_raw_clean (from split) if engine_raw is all null
    if df["engine_raw"].isna().all():
        df["engine_cc"] = df["engine_raw_clean"].apply(parse_engine)
    else:
        df["engine_cc"] = df["engine_raw"].apply(parse_engine)
        # Fill gaps from split field
        mask = df["engine_cc"].isna()
        df.loc[mask, "engine_cc"] = df.loc[mask, "engine_raw_clean"].apply(parse_engine)

    # ── Step 2: Extract make and model from title ────────────────────────────
    df["make"]  = df["title"].apply(extract_make)
    df["model"] = df.apply(lambda r: extract_model(r["title"], r["make"]), axis=1)

    # ── Step 3: Standardise categoricals ─────────────────────────────────────
    # Transmission: use split field (transmission_clean) if original is all null
    if df["transmission"].isna().all():
        df["transmission"] = df["transmission_clean"].apply(standardise_transmission)
    else:
        df["transmission"] = df["transmission"].apply(standardise_transmission)
        mask = df["transmission"] == "Unknown"
        df.loc[mask, "transmission"] = df.loc[mask, "transmission_clean"].apply(standardise_transmission)

    df["fuel_type"] = df["fuel_type_clean"].apply(standardise_fuel)

    # Assembly: use original if present, else default to Unknown
    if df["assembly"].isna().all():
        df["assembly"] = "Unknown"
    else:
        df["assembly"] = df["assembly"].apply(standardise_assembly)

    # City: use city_raw if present, else extract from title
    if df["city_raw"].isna().all():
        log.warning("city_raw is fully empty — city will be set to 'Unknown'.")
        df["city"] = "Unknown"
    else:
        df["city"] = df["city_raw"].apply(clean_city)

    # ── Step 4: Remove duplicates ─────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["title", "price_raw", "mileage_raw", "city_raw"],
                            keep="first")
    report["1_after_dedup"] = len(df)
    log.info("After dedup: %d  (removed %d)", len(df), before - len(df))

    # ── Step 5: Drop rows with missing critical fields ────────────────────────
    before = len(df)
    df = df.dropna(subset=["price_pkr", "model_year", "mileage_km"])
    report["2_after_drop_nulls"] = len(df)
    log.info("After dropping nulls in price/year/mileage: %d  (removed %d)",
             len(df), before - len(df))

    # ── Step 6: Sanity filters ────────────────────────────────────────────────
    before = len(df)
    df = df[df["model_year"].between(1980, CURRENT_YEAR)]
    df = df[df["mileage_km"] > 0]
    df = df[df["price_pkr"]  > 0]
    report["3_after_sanity"] = len(df)
    log.info("After sanity filters (year 1980-%d, mileage>0, price>0): %d  (removed %d)",
             CURRENT_YEAR, len(df), before - len(df))

    # ── Step 7: Outlier removal (IQR method on price and mileage) ─────────────
    before = len(df)
    for col in ["price_pkr", "mileage_km"]:
        q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
        df = df[df[col].between(q1, q3)]
    report["4_after_outliers"] = len(df)
    log.info("After outlier removal (1st–99th percentile): %d  (removed %d)",
             len(df), before - len(df))

    # ── Step 8: Feature engineering ──────────────────────────────────────────
    df["car_age"]          = CURRENT_YEAR - df["model_year"].astype(int)
    df["mileage_per_year"] = df["mileage_km"] / df["car_age"].replace(0, 1)

    # ── Step 9: Select and order final columns ────────────────────────────────
    final_cols = [
        "make", "model", "model_year", "car_age",
        "mileage_km", "mileage_per_year",
        "engine_cc", "fuel_type", "transmission",
        "assembly", "city",
        "price_pkr",           # ← target variable
    ]
    # Keep only columns that exist
    final_cols = [c for c in final_cols if c in df.columns]
    df = df[final_cols].reset_index(drop=True)

    # ── Report ────────────────────────────────────────────────────────────────
    log.info("\n=== Cleaning Report ===")
    for step, count in report.items():
        log.info("  %-35s : %d rows", step, count)
    log.info("  %-35s : %d rows  ✓", "5_final", len(df))

    os.makedirs(os.path.dirname(os.path.abspath(clean_path)), exist_ok=True)
    df.to_csv(clean_path, index=False, encoding="utf-8-sig")
    log.info("Saved cleaned data to %s", clean_path)

    return df


if __name__ == "__main__":
    df_clean = clean()
    print("\nShape:", df_clean.shape)
    print(df_clean.head())
    print("\nData types:\n", df_clean.dtypes)
    print("\nMissing values:\n", df_clean.isnull().sum())
