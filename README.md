# PakWheels Used Car Price Prediction

**Course:** AIL-301 Machine Learning Lab | Fall 2026  
**University:** Bahria University, Karachi Campus  
**Group:** Baqar Rizvi (02-134241-060) | Saim Ali Ghafoor (02-134241-078)

---

## Project Overview
A machine learning system that estimates the asking price of a used car from its listing details, trained on real listings scraped from [PakWheels](https://www.pakwheels.com/used-cars) — Pakistan's largest online car marketplace.

---

## Results

| Model | CV R² | Test MAE | Test MAPE |
|---|---|---|---|
| Baseline (Mean) | -0.001 | PKR 23.86 Lakh | 67.09% |
| Linear Regression | 0.864 | PKR 8.60 Lakh | 17.42% |
| KNN Regressor | 0.901 | PKR 8.20 Lakh | 17.40% |
| Decision Tree | 0.879 | PKR 8.89 Lakh | 17.61% |
| **Random Forest** | **0.917** | **PKR 7.31 Lakh** | **14.15%** |
| MLP Regressor | 0.734 | unstable | unstable |

**Best model: Random Forest (CV R² = 0.917)**

---

## Algorithms Used (AIL-301 Syllabus)
- Lab 2  — Data Wrangling & Cleaning
- Lab 3  — Exploratory Data Analysis
- Lab 4  — Linear Regression
- Lab 6  — K-Nearest Neighbour Regressor
- Lab 9  — Decision Tree Regressor
- Lab 10 — Random Forest Regressor
- Lab 12 — Web Scraping with Beautiful Soup
- Lab 13 — Neural Network (MLP Regressor)

---

## Project Structure

```
├── scraper/
│   ├── pakwheels_scraper.py   # Scrapes listings from PakWheels
│   └── clean_data.py          # Cleans and engineers features
├── notebooks/
│   ├── 01_EDA.ipynb           # Exploratory data analysis
│   └── 02_modelling.ipynb     # Model training and evaluation
├── app/
│   └── app.py                 # Streamlit web app (3 pages)
├── models/                    # Saved trained model (generated)
├── data/                      # CSV data and plots (generated)
├── Project_Report.docx        # Final project report
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Scrape data
```bash
python scraper/pakwheels_scraper.py
```

### 3. Clean data
```bash
python scraper/clean_data.py
```

### 4. Run EDA notebook
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### 5. Train models
```bash
jupyter notebook notebooks/02_modelling.ipynb
```

### 6. Launch the app
```bash
streamlit run app/app.py
```

---

## Features Used
- Make, Model, Model Year, Car Age
- Mileage (km), Mileage per Year
- Engine Capacity (cc), Fuel Type, Transmission

## Tools
Python 3 · scikit-learn · pandas · NumPy · BeautifulSoup · Matplotlib · Seaborn · Streamlit · joblib
