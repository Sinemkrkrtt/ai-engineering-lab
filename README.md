# E-Commerce Data Processing & Anomaly Detection Pipeline

A modular, object-oriented data engineering pipeline built with Python, Pandas, and NumPy to clean raw e-commerce transaction logs, detect statistical price anomalies, and generate structured business intelligence reports.

## Architecture & Pipeline Flow

1. **DataLoader:** Safely ingests raw CSV datasets (`541,909` records) with encoding handling and extracts initial missing/duplicate statistics.
2. **DataCleaner:** Implements method chaining to deduplicate records, handle missing values, enforce datetime/integer schemas, and engineer the `TotalRevenue` feature.
3. **AnomalyDetector:** Filters invalid/returned transactions (`Quantity <= 0` or `UnitPrice <= 0`) and applies NumPy-based **$3\sigma$ (Z-Score) statistical thresholding** to isolate extreme price outliers.
4. **ReportGenerator:** Exports the cleaned dataset (`392,471` valid records) and generates a structured JSON summary report (`output/summary_report.json`).

## Tech Stack
- **Language:** Python 3
- **Data Manipulation & Math:** Pandas, NumPy
- **Design Pattern:** Object-Oriented Programming (OOP), Method Chaining

## How to Run

```bash
# 1. Clone the repository
git clone [https://github.com/Sinemkrkrtt/ecommerce_analyzer.git](https://github.com/Sinemkrkrtt/ecommerce_analyzer.git)
cd ecommerce_analyzer

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline
python main.py