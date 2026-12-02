
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# STEP 1: LOAD DATA

sales = pd.read_csv("used_car_sales.csv")
auction = pd.read_csv("auction_lots.csv")

print("DATA OVERVIEW")
print("Historical sales:", sales.shape)
print("Auction lots:", auction.shape)

print("\nMissing values - historical sales:")
print(sales.isnull().sum())

print("\nMissing values - auction lots:")
print(auction.isnull().sum())

# STEP 2: PREPARE DATA

# Convert accident history into a binary variable
sales["Accident"] = sales["Accident"].map({"yes": 1, "no": 0})
auction["Accident"] = auction["Accident"].map({"yes": 1, "no": 0})

features = [
    "Mileage_K",
    "Age_Years",
    "Horsepower",
    "Accident",
    "Num_Owners"
]

X = sales[features]
y = sales["Sale_Price"]

# STEP 3: TRAIN/TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

print("\nDATA SPLIT")
print("Total historical cars:", len(sales))
print("Training cars:", len(X_train))
print("Testing cars:", len(X_test))
print("Auction cars:", len(auction))

# STEP 4: ESTABLISH BASELINE

baseline_price = y_train.mean()
lot_cost = 1500

print("\nBASELINE MODEL")
print(f"Average training sale price: ${baseline_price:,.2f}")
print(f"Cost to prepare each car: ${lot_cost:,.2f}")
print(f"Auction price threshold: ${baseline_price - lot_cost:,.2f}")


# STEP 5: FIT MULTIPLE LINEAR REGRESSION

# Verify that accident encoding worked
assert not sales[features].isna().any().any()
assert not auction[features].isna().any().any()

# Add an intercept to the regression
X_train_reg = sm.add_constant(X_train.astype(float))

# Fit the model using training data only
full_model = sm.OLS(y_train, X_train_reg).fit()

print("\nFULL REGRESSION MODEL")
print(full_model.summary())

# Display coefficients and p-values
coefficient_table = pd.DataFrame({
    "Coefficient": full_model.params,
    "P_Value": full_model.pvalues
})

coefficient_table["Significant"] = (
    coefficient_table["P_Value"] < 0.05
)

print("\nCOEFFICIENT ANALYSIS")
print(coefficient_table.round(4))

print("\nTRAINING MODEL FIT")
print(f"R-squared: {full_model.rsquared:.4f}")
print(f"Adjusted R-squared: {full_model.rsquared_adj:.4f}")


# STEP 6: FIT REDUCED REGRESSION MODEL

# Remove the statistically insignificant feature
reduced_features = [
    "Mileage_K",
    "Age_Years",
    "Horsepower",
    "Accident"
]

# Prepare reduced training data
X_train_reduced = sm.add_constant(
    X_train[reduced_features].astype(float)
)

# Fit reduced model
reduced_model = sm.OLS(
    y_train,
    X_train_reduced
).fit()

print("\nREDUCED REGRESSION MODEL")
print(reduced_model.summary())

# Compare both models
model_comparison = pd.DataFrame({
    "Model": ["Full Model", "Reduced Model"],
    "Features": [5, 4],
    "R_Squared": [
        full_model.rsquared,
        reduced_model.rsquared
    ],
    "Adjusted_R_Squared": [
        full_model.rsquared_adj,
        reduced_model.rsquared_adj
    ]
})

print("\nMODEL COMPARISON")
print(model_comparison.round(4).to_string(index=False))

print("\nREDUCED MODEL COEFFICIENTS")
print(pd.DataFrame({
    "Coefficient": reduced_model.params,
    "P_Value": reduced_model.pvalues
}).round(4))

# Select final v1 based on training adjusted R-squared
if reduced_model.rsquared_adj >= full_model.rsquared_adj:
    v1_model = reduced_model
    v1_features = reduced_features
    selected_model = "Reduced Model"
else:
    v1_model = full_model
    v1_features = features
    selected_model = "Full Model"

print("\nFINAL MODEL SELECTION")
print("V1:", selected_model)
print("Features:", v1_features)
print(f"Adjusted R-squared: {v1_model.rsquared_adj:.4f}")


# STEP 7: EVALUATE ON TEST DATA

# Baseline predictions: same average price for every car
baseline_predictions = np.full(
    len(y_test),
    baseline_price
)

# V1 predictions: individualized price for each car
X_test_reg = sm.add_constant(
    X_test[v1_features].astype(float),
    has_constant="add"
)

v1_predictions = v1_model.predict(X_test_reg)

# Calculate test R-squared
baseline_r2 = r2_score(y_test, baseline_predictions)
v1_r2 = r2_score(y_test, v1_predictions)

# Calculate test RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

v1_rmse = np.sqrt(
    mean_squared_error(y_test, v1_predictions)
)

# Calculate prediction error improvement
rmse_reduction = (
    (baseline_rmse - v1_rmse) / baseline_rmse
) * 100

# Compare performance
test_comparison = pd.DataFrame({
    "Model": ["Baseline", "V1"],
    "Test_R2": [baseline_r2, v1_r2],
    "Test_RMSE": [baseline_rmse, v1_rmse]
})

print("\nTEST SET PERFORMANCE")
print("Number of unseen test cars:", len(y_test))
print(test_comparison.round(4).to_string(index=False))

print("\nPREDICTION ERROR IMPROVEMENT")
print(f"Baseline RMSE: ${baseline_rmse:,.2f}")
print(f"V1 RMSE: ${v1_rmse:,.2f}")
print(f"Dollar error reduction: ${baseline_rmse - v1_rmse:,.2f}")
print(f"Percentage error reduction: {rmse_reduction:.2f}%")


# STEP 8: VISUALIZE TEST PERFORMANCE

from matplotlib.ticker import StrMethodFormatter

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    sharex=True, sharey=True
)

# Use identical axis limits
all_values = np.concatenate([
    y_test.to_numpy(),
    baseline_predictions,
    v1_predictions.to_numpy()
])

lower = all_values.min() - 1000
upper = all_values.max() + 1000

models = [
    ("Baseline", baseline_predictions,
     baseline_r2, baseline_rmse),
    ("V1: Linear Regression", v1_predictions,
     v1_r2, v1_rmse)
]

for ax, (name, predictions, r2, rmse) in zip(axes, models):

    ax.scatter(
        y_test,
        predictions,
        alpha=0.7,
        s=35
    )

    # Perfect prediction reference line
    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="black",
        label="Perfect prediction"
    )

    ax.set_title(
        f"{name}\n"
        f"R² = {r2:.3f} | RMSE = ${rmse:,.0f}"
    )

    ax.set_xlabel("Actual Sale Price")
    ax.set_ylabel("Predicted Sale Price")

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.xaxis.set_major_formatter(
        StrMethodFormatter("${x:,.0f}")
    )

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("${x:,.0f}")
    )

    ax.grid(alpha=0.15)
    ax.legend()

fig.suptitle(
    "Predicted vs. Actual Sale Prices",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "predicted_vs_actual.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCHART SAVED")
print("predicted_vs_actual.png")

# STEP 9: AUCTION PURCHASING DECISIONS

def dealer_decision(car_features, auction_price, policy="v1"):
    if policy == "baseline":
        predicted_price = baseline_price
    elif policy == "v1":
        car_data = pd.DataFrame([car_features])
        car_data = sm.add_constant(
            car_data[v1_features].astype(float),
            has_constant="add"
        )
        predicted_price = v1_model.predict(car_data).iloc[0]
    else:
        raise ValueError("Unknown policy")

    return "BUY" if predicted_price > auction_price + lot_cost else "PASS"


# Predict auction resale prices
X_auction = sm.add_constant(
    auction[v1_features].astype(float),
    has_constant="add"
)

auction["Baseline_Predicted_Price"] = baseline_price
auction["V1_Predicted_Price"] = v1_model.predict(X_auction)

# Apply purchasing rules
auction["Baseline_Decision"] = auction.apply(
    lambda row: dealer_decision(
        row[v1_features].to_dict(),
        row["Auction_Price"],
        "baseline"
    ),
    axis=1
)

auction["V1_Decision"] = auction.apply(
    lambda row: dealer_decision(
        row[v1_features].to_dict(),
        row["Auction_Price"],
        "v1"
    ),
    axis=1
)

# Display purchasing decisions
print("\nBASELINE DECISIONS")
print(auction["Baseline_Decision"].value_counts())

print("\nV1 DECISIONS")
print(auction["V1_Decision"].value_counts())


# STEP 10: CALCULATE BUSINESS VALUE

# Actual profit if a car is purchased
auction["Actual_Profit"] = (
    auction["Later_Sale_Price"]
    - auction["Auction_Price"]
    - lot_cost
)

# Profit earned under each purchasing policy
auction["Baseline_Profit"] = np.where(
    auction["Baseline_Decision"] == "BUY",
    auction["Actual_Profit"],
    0
)

auction["V1_Profit"] = np.where(
    auction["V1_Decision"] == "BUY",
    auction["Actual_Profit"],
    0
)

# Count cars purchased
baseline_bought = (
    auction["Baseline_Decision"] == "BUY"
).sum()

v1_bought = (
    auction["V1_Decision"] == "BUY"
).sum()

# Count money-losing purchases
baseline_losses = (
    auction["Baseline_Profit"] < 0
).sum()

v1_losses = (
    auction["V1_Profit"] < 0
).sum()

# Calculate total profit
baseline_total_profit = auction["Baseline_Profit"].sum()
v1_total_profit = auction["V1_Profit"].sum()

# Calculate incremental business value
incremental_profit = (
    v1_total_profit - baseline_total_profit
)

# Compare business performance
business_comparison = pd.DataFrame({
    "Metric": [
        "Auction lots evaluated",
        "Cars purchased",
        "Cars passed",
        "Money-losing purchases",
        "Total profit",
        "Profit per purchased car",
        "Profit per auction lot"
    ],
    "Baseline": [
        len(auction),
        baseline_bought,
        len(auction) - baseline_bought,
        baseline_losses,
        baseline_total_profit,
        baseline_total_profit / baseline_bought,
        baseline_total_profit / len(auction)
    ],
    "V1": [
        len(auction),
        v1_bought,
        len(auction) - v1_bought,
        v1_losses,
        v1_total_profit,
        v1_total_profit / v1_bought,
        v1_total_profit / len(auction)
    ]
})

print("\nBUSINESS VALUE COMPARISON")
print(business_comparison.round(2).to_string(index=False))

print("\nINCREMENTAL BUSINESS VALUE")
print(f"Baseline profit: ${baseline_total_profit:,.2f}")
print(f"V1 profit: ${v1_total_profit:,.2f}")
print(f"Additional profit: ${incremental_profit:,.2f}")

print(
    f"Change in money-losing purchases: "
    f"{v1_losses - baseline_losses}"
)

if baseline_total_profit > 0:
    profit_improvement = (
        incremental_profit / baseline_total_profit
    ) * 100

    print(f"Profit improvement: {profit_improvement:.2f}%")

# Export results for verification
auction.to_csv("auction_analysis.csv", index=False)

business_comparison.to_csv(
    "business_comparison.csv",
    index=False
)

print("\nRESULTS EXPORTED")
print("auction_analysis.csv")
print("business_comparison.csv")


# STEP 11: ADDITIONAL BUSINESS METRICS

baseline_loss_rate = (
    baseline_losses / baseline_bought
) * 100

v1_loss_rate = (
    v1_losses / v1_bought
) * 100

loss_reduction = (
    (baseline_losses - v1_losses) / baseline_losses
) * 100

additional_profit_per_lot = (
    incremental_profit / len(auction)
)

print("\nFINAL BUSINESS METRICS")

print(f"Baseline loss rate: {baseline_loss_rate:.2f}%")
print(f"V1 loss rate: {v1_loss_rate:.2f}%")

print(
    f"Loss rate improvement: "
    f"{baseline_loss_rate - v1_loss_rate:.2f} percentage points"
)

print(f"Reduction in losing purchases: {loss_reduction:.2f}%")

print(
    f"Additional profit per auction lot: "
    f"${additional_profit_per_lot:,.2f}"
)

print("\nFINAL PROJECT SUMMARY")
print(f"Training adjusted R2: {v1_model.rsquared_adj:.4f}")
print(f"Test R2: {v1_r2:.4f}")
print(f"RMSE reduction: {rmse_reduction:.2f}%")
print(f"Incremental auction profit: ${incremental_profit:,.2f}")


# STEP 12: RMSE COMPARISON CHART

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    ["Baseline", "V1"],
    [baseline_rmse, v1_rmse],
    color=["#A6A6A6", "#24476B"],
    width=0.5
)

ax.bar_label(
    bars,
    labels=[
        f"${baseline_rmse:,.0f}",
        f"${v1_rmse:,.0f}"
    ],
    padding=5,
    fontsize=12
)

ax.set_title("Prediction Error on 72 Test Cars")
ax.set_ylabel("RMSE ($)")
ax.set_ylim(0, max(baseline_rmse, v1_rmse) * 1.2)

ax.yaxis.set_major_formatter(
    StrMethodFormatter("${x:,.0f}")
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("rmse_comparison.png", dpi=300)
plt.close()


# STEP 13: AUCTION PROFIT COMPARISON

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    ["Baseline", "V1"],
    [baseline_total_profit, v1_total_profit],
    color=["#B85C5C", "#24476B"],
    width=0.5
)

ax.axhline(0, color="black", linewidth=0.8)

ax.bar_label(
    bars,
    labels=[
        f"-${abs(baseline_total_profit):,.0f}",
        f"${v1_total_profit:,.0f}"
    ],
    padding=6,
    fontsize=12
)

ax.set_title("Total Profit Across 40 Auction Lots")
ax.set_ylabel("Total Profit ($)")
ax.set_ylim(-9000, 20000)

ax.yaxis.set_major_formatter(
    StrMethodFormatter("${x:,.0f}")
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("auction_profit_comparison.png", dpi=300)
plt.close()

print("\nADDITIONAL CHARTS SAVED")
print("rmse_comparison.png")
print("auction_profit_comparison.png")

# STEP 14: BUSINESS VALUE COMPARISON TABLE

table_data = [
    ["Cars bought", baseline_bought, v1_bought],
    ["Money-losing cars bought", baseline_losses, v1_losses],
    [
        "Total profit",
        f"-${abs(baseline_total_profit):,.0f}"
        if baseline_total_profit < 0
        else f"${baseline_total_profit:,.0f}",
        f"${v1_total_profit:,.0f}"
    ]
]

fig, ax = plt.subplots(figsize=(8, 2.5))

ax.axis("off")

table = ax.table(
    cellText=table_data,
    colLabels=["Metric", "Baseline", "V1"],
    cellLoc="center",
    colWidths=[0.50, 0.25, 0.25],
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 2.3)

# Format table
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#D1D5DB")
    cell.set_linewidth(0.8)

    if row == 0:
        cell.set_facecolor("#24476B")
        cell.set_text_props(color="white", weight="bold")
    else:
        cell.set_facecolor("white")

    if col == 0 and row > 0:
        cell.set_text_props(ha="left")

    if row == 3:
        cell.set_text_props(weight="bold")

# Highlight profit results
table[(3, 1)].set_text_props(color="#B91C1C")
table[(3, 2)].set_text_props(color="#15803D")

ax.set_title(
    "40 Lots From One Recent Auction",
    fontsize=14,
    fontweight="bold",
    pad=15
)

plt.tight_layout()

plt.savefig(
    "auction_comparison_table.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("Auction comparison table saved.")