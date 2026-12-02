
# Used Car Regression Analysis

## Objective

Use multiple linear regression to predict used car retail sale prices and determine whether a model-based purchasing policy improves auction profitability compared to an average-price baseline.

## Data

The analysis uses two provided datasets:

- `used_car_sales.csv`: 240 vehicle sales from the last year.
- `auction_lots.csv`: 40 vehicles from one recent auction.

Historical sales were randomly split into:

- Training: 168 observations (70%)
- Testing: 72 observations (30%)
- Random state: 42

The 40 auction lots were excluded from model training.

## Methodology

The baseline predicts the average training-set sale price of $25,851.19 for every vehicle.

V1 uses multiple linear regression to predict retail sale price based on four features:

- Mileage (thousands of miles)
- Vehicle age (years)
- Horsepower
- Accident history

Number of previous owners was removed due to its statistical insignificance (p = 0.8653). Removing this variable increased training adjusted R² from 0.8691 to 0.8698.

## Model Performance

Both models were evaluated on 72 unseen test observations.

| Metric | Baseline | V1 |
|---|---:|---:|
| Test R² | -0.0137 | 0.8227 |
| Test RMSE | $6,494.15 | $2,716.14 |

V1 reduced prediction error by 58.18%.

![Predicted vs. Actual Sale Prices](predicted_vs_actual.png)

## Business Decision

Purchase a vehicle if its predicted retail sale price exceeds the auction price plus the $1,500 preparation cost. Otherwise, pass.

Actual profit for each purchased vehicle is calculated as:

Profit = Later Sale Price - Auction Price - $1,500

Vehicles that are passed generate zero profit.

## Business Results

Both purchasing policies were evaluated on the same 40 auction lots.

| Metric | Baseline | V1 |
|---|---:|---:|
| Cars purchased | 14 | 17 |
| Cars passed | 26 | 23 |
| Money-losing purchases | 10 | 6 |
| Total profit | -$6,000 | $15,800 |
| Profit per auction lot | -$150 | $395 |

V1 generated $21,800 in additional profit and reduced the number of money-losing purchases by 40%.

These results support piloting the regression-based purchasing policy. However, the financial results reflect one auction and do not guarantee future profitability.

## Repository Contents

| File | Description |
|---|---|
| `main.py` | Complete Python analysis |
| `used_car_sales.csv` | Historical vehicle sales |
| `auction_lots.csv` | Auction evaluation dataset |
| `requirements.txt` | Python dependencies |
| `predicted_vs_actual.png` | Test-set prediction chart |
| `auction_analysis.csv` | Vehicle-level predictions, decisions and profits |
| `business_comparison.csv` | Purchasing policy comparison |

## Reproducing the Analysis

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python3 main.py
```

The script reproduces all regression results, evaluation metrics, purchasing decisions, profitability calculations and generated output files.

