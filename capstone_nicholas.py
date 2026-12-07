
"""
ISM2411 Accounting Capstone
Accounts Payable Ledger Analysis
Nicholas Silvestri

Business Questions:
1. Which vendors account for the highest total payout volume,
   and what percentage of total accounts payable do they represent?
2. Which expense categories have the longest payment processing delays?
3. What is the overall impact of duplicate invoice entries on the ledger?
4. Is there a monthly or quarterly surge in cash disbursements,
   and how do the top 10% largest invoices skew total outflows?

AI Disclosure:
AI assistance was used for reviewing Python syntax,
identifying potential coding errors, and improving code organization.
Business questions, analysis decisions, and interpretation
of findings were completed by me.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import FuncFormatter

# Set project directory
BASE_DIR = Path(__file__).resolve().parent

# Create charts folder
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# Create data folder if it does not already exist
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Load original accounting dataset
DATA_FILE = DATA_DIR / "capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)

#---1. Initial Data Inspection---

print("\nInitial Data Inspection")

print("\nDataset dimensions:")
print(df.shape)

print("\nFirst five records:")
print(df.head())

print("\nColumn information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe(include="all"))

print("\nUnique values in text columns:")
for column in df.select_dtypes(include=["object"]).columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

print("\nInitial inspection completed.")

#---Initial Data Quality Observations---

# 1. Invoice Date contains missing values.
# 2. Invoice Date has inconsistent date formats.
# 3. Department contains missing values.
# 4. Days To Pay contains missing values.
# 5. Amount is stored as text instead of numeric data.
# 6. Expense Category contains inconsistent capitalization and misspellings.
# 7. Days To Pay contains suspicious values of 9999.
# 8. Duplicate invoice records need to be identified.
# 9. Negative invoice amounts may represent credits or adjustments.

#---2. Additional Data Quality Investigation---

print("\nAdditional Data Quality Checks")

print("\nExact duplicate rows:")
print(df.duplicated().sum())

print("\nRepeated invoice numbers:")
print(df["Invoice Number"].duplicated().sum())

print("\nRepeated invoice records:")
print(
    df[df["Invoice Number"].duplicated(keep=False)]
    .sort_values("Invoice Number")
    .head(20)
)

print("\nInvoices with 9999 days to pay:")
print(df[df["Days To Pay"] == 9999])

print("\nDays To Pay distribution:")
print(df["Days To Pay"].describe())

print("\nNegative invoice amounts:")
print(
    df[df["Amount"].astype(str).str.contains("-", na=False)]
    [["Invoice Number", "Vendor", "Amount"]]
    .head(20)
)

parsed_dates = pd.to_datetime(
    df["Invoice Date"],
    errors="coerce",
    format="mixed"
)

print("\nUnparseable invoice dates:")
print(
    df.loc[
        parsed_dates.isna(),
        "Invoice Date"
    ].value_counts(dropna=False)
)

print("\nAdditional investigation completed.")

#---3. Data Cleaning---

print("\nStarting Data Cleaning...")

# Keep a copy of the original data for duplicate impact analysis
raw_df = df.copy()

# Standardize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Convert invoice dates into datetime format.
# Invalid dates become NaT so they can be handled separately.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"],
    errors="coerce",
    format="mixed"
)

# Convert invoice amounts into numeric values.
# Removing currency symbols and commas allows financial calculations.
df["amount"] = pd.to_numeric(
    df["amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

# Standardize expense category names
df["expense_category"] = (
    df["expense_category"]
    .str.strip()
    .str.title()
)

# Correct misspelled expense categories
df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})

# Remove exact duplicate invoice entries.
# Exact duplicates would otherwise inflate accounts payable totals.
duplicates_removed = df.duplicated().sum()
df = df.drop_duplicates()

print("Exact duplicate rows removed:", duplicates_removed)

# Remove impossible payment processing values.
# 9999 is an invalid placeholder, not a realistic payment delay.
invalid_delays = (df["days_to_pay"] == 9999).sum()

df.loc[
    df["days_to_pay"] == 9999,
    "days_to_pay"
] = float("nan")

print("Impossible payment delays corrected:", invalid_delays)

# Fill missing department names with Unknown.
# This preserves invoices without inventing department assignments.
df["department"] = df["department"].fillna("Unknown")

# Remove invoices without valid dates because dates are needed
# for monthly and quarterly spending analysis.
missing_dates = df["invoice_date"].isna().sum()
df = df.dropna(subset=["invoice_date"])

print("Invoices removed for invalid dates:", missing_dates)

# Remove invoices without valid amounts because they cannot
# contribute reliably to financial calculations.
missing_amounts = df["amount"].isna().sum()
df = df.dropna(subset=["amount"])

print("Invoices removed for invalid amounts:", missing_amounts)

# Display cleaning results
print("\nCleaning Results")

print("Original records:", len(raw_df))
print("Cleaned records:", len(df))

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned expense categories:")
print(df["expense_category"].value_counts())

# Save cleaned dataset
df.to_csv(
    DATA_DIR / "clean_data.csv",
    index=False
)

print("\nCleaned dataset saved to data/clean_data.csv")

#---4. Duplicate Invoice Financial Impact---

# Convert original invoice amounts into numeric values
raw_df["Amount Numeric"] = pd.to_numeric(
    raw_df["Amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

# Calculate original ledger total
original_total = raw_df["Amount Numeric"].sum()

# Calculate ledger total after removing exact duplicates
duplicate_clean_df = raw_df.drop_duplicates()

duplicate_clean_total = (
    duplicate_clean_df["Amount Numeric"].sum()
)

# Calculate duplicate financial impact
duplicate_impact = original_total - duplicate_clean_total

duplicate_percentage = (
    duplicate_impact / original_total * 100
    if original_total != 0 else 0
)

print("\nDuplicate Invoice Impact")

print(f"Original Ledger Total: ${original_total:,.2f}")

print(
    f"Ledger Total After Removing Duplicates: "
    f"${duplicate_clean_total:,.2f}"
)

print(f"Duplicate Entry Impact: ${duplicate_impact:,.2f}")

print(f"Duplicate Impact Percentage: {duplicate_percentage:.2f}%")

print("\nInterpretation:")

print(
    f"Duplicate invoice entries increased the original ledger "
    f"by ${duplicate_impact:,.2f}, representing "
    f"{duplicate_percentage:.2f}% of the original ledger total."
)

# Create ONE duplicate invoice impact visualization
fig, ax = plt.subplots(figsize=(10, 6))

duplicate_labels = [
    "Original Ledger",
    "After Removing Duplicates"
]

duplicate_values = [
    original_total,
    duplicate_clean_total
]

bars = ax.barh(
    duplicate_labels,
    duplicate_values,
    color=["steelblue", "seagreen"],
    height=0.5
)

# Zoom in to make the difference visible
ax.set_xlim(
    duplicate_clean_total * 0.995,
    original_total * 1.005
)

ax.set_title("Financial Impact of Duplicate Invoice Entries")
ax.set_xlabel("Total Invoice Amount (Millions of Dollars)")
ax.set_ylabel("Ledger Comparison")

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.2f}M")
)

# Place labels inside the bars
for bar, value in zip(bars, duplicate_values):
    ax.text(
        value - 10000,
        bar.get_y() + bar.get_height() / 2,
        f"${value:,.2f}",
        ha="right",
        va="center",
        fontsize=9,
        color="white",
        fontweight="bold"
    )

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "duplicate_invoice_impact.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

#---5. Load Cleaned Dataset---

clean_df = pd.read_csv(
    DATA_DIR / "clean_data.csv"
)

clean_df["invoice_date"] = pd.to_datetime(
    clean_df["invoice_date"]
)

# Calculate total accounts payable
total_ap = clean_df["amount"].sum()

#---6. Vendor Payout Analysis---

print("\nVendor Payout Analysis")

# Calculate total spending by vendor
vendor_totals = (
    clean_df.groupby("vendor")["amount"]
    .sum()
    .sort_values(ascending=False)
)

# Calculate percentage of total spending
vendor_percentages = (
    vendor_totals / total_ap * 100
    if total_ap != 0 else vendor_totals * 0
)

# Combine results
vendor_analysis = pd.DataFrame({
    "Total Payout": vendor_totals,
    "Percentage of Total AP": vendor_percentages
})

print("\nTop 10 Vendors by Total Payout:")
print(vendor_analysis.head(10).round(2))

print(f"\nTotal Accounts Payable: ${total_ap:,.2f}")

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))

vendor_analysis.head(10)["Total Payout"].sort_values().plot(
    kind="barh",
    ax=ax,
    color="steelblue"
)

ax.set_title("Top 10 Vendors by Total Payout")
ax.set_xlabel("Total Payout (Millions of Dollars)")
ax.set_ylabel("Vendor")

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

for i, vendor in enumerate(
    vendor_analysis.head(10)["Total Payout"].sort_values().index
):
    value = vendor_analysis.loc[vendor, "Total Payout"]

    percentage = vendor_analysis.loc[
        vendor, "Percentage of Total AP"
    ]

    ax.text(
        value,
        i,
        f" {percentage:.1f}%",
        va="center",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "vendor_payout_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


#---7. Payment Processing Delay Analysis---

print("\nPayment Processing Delay Analysis")

# Calculate average payment time by expense category.
# Missing payment delays are excluded from the averages.
category_delays = (
    clean_df.dropna(subset=["days_to_pay"])
    .groupby("expense_category")["days_to_pay"]
    .agg(["mean", "median", "count"])
    .sort_values(by="mean", ascending=False)
)

print("\nPayment Processing Delays by Expense Category:")
print(category_delays.round(2))

print("\nPayment Delay Analysis:")

print(
    "Overall Average Payment Time:",
    round(clean_df["days_to_pay"].mean(), 2), "days"
)

print(
    "Overall Median Payment Time:",
    round(clean_df["days_to_pay"].median(), 2), "days"
)

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))

category_delays["mean"].sort_values().plot(
    kind="barh",
    ax=ax,
    color="darkorange"
)

ax.set_title("Average Payment Processing Time by Expense Category")
ax.set_xlabel("Average Payment Processing Time (Days)")
ax.set_ylabel("Expense Category")

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "category_payment_delays.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

#---8. Department Spending Analysis---

print("\nDepartment Spending Analysis")

# Calculate total spending by department
department_totals = (
    clean_df.groupby("department")["amount"]
    .sum()
    .sort_values(ascending=False)
)

# Calculate percentage of total spending
department_percentages = (
    department_totals / total_ap * 100
    if total_ap != 0 else department_totals * 0
)

# Combine results
department_analysis = pd.DataFrame({
    "Total Spending": department_totals,
    "Percentage of Total AP": department_percentages
})

print("\nDepartment Spending:")
print(department_analysis.round(2))

print(f"\nTotal Accounts Payable: ${total_ap:,.2f}")

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))

department_analysis.head(10)["Total Spending"].sort_values().plot(
    kind="barh",
    ax=ax,
    color="seagreen"
)

ax.set_title("Department Spending Analysis")
ax.set_xlabel("Total Spending (Millions of Dollars)")
ax.set_ylabel("Department")

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "department_spending_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

#---Payment Terms Analysis---

print("\nPayment Terms Analysis")

payment_terms_analysis = (
    clean_df.groupby("payment_terms")["amount"]
    .agg(["sum", "count", "mean"])
    .sort_values(by="sum", ascending=False)
)

payment_terms_analysis.columns = [
    "Total Spending",
    "Number of Invoices",
    "Average Invoice Amount"
]

print("\nSpending by Payment Terms:")
print(payment_terms_analysis.round(2))

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))

payment_terms_analysis["Total Spending"].sort_values().plot(
    kind="barh",
    ax=ax,
    color="mediumpurple"
)

ax.set_title("Accounts Payable Spending by Payment Terms")
ax.set_xlabel("Total Spending (Millions of Dollars)")
ax.set_ylabel("Payment Terms")

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "payment_terms_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

#---9. Monthly and Quarterly Spending Analysis---

print("\nMonthly and Quarterly Spending Analysis")

# Calculate total spending by month
monthly_spending = (
    clean_df.groupby(
        clean_df["invoice_date"].dt.to_period("M")
    )["amount"]
    .sum()
    .sort_index()
)

print("\nMonthly Accounts Payable Spending:")
print(monthly_spending)

# Calculate total spending by quarter
quarterly_spending = (
    clean_df.groupby(
        clean_df["invoice_date"].dt.to_period("Q")
    )["amount"]
    .sum()
    .sort_index()
)

print("\nQuarterly Accounts Payable Spending:")
print(quarterly_spending)

# Identify the highest-spending month
if not monthly_spending.empty:
    print(
        "\nHighest Spending Month:",
        monthly_spending.idxmax(),
        f"(${monthly_spending.max():,.2f})"
    )

# Identify the highest-spending quarter
if not quarterly_spending.empty:
    print(
        "Highest Spending Quarter:",
        quarterly_spending.idxmax(),
        f"(${quarterly_spending.max():,.2f})"
    )

# Create monthly spending visualization
fig, ax = plt.subplots(figsize=(10, 6))

monthly_spending.plot(
    kind="line",
    ax=ax,
    marker="o",
    color="purple"
)

ax.set_title("Monthly Accounts Payable Spending")
ax.set_xlabel("Invoice Month")
ax.set_ylabel("Total Spending (Millions of Dollars)")

ax.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "monthly_spending_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Create quarterly spending visualization
fig, ax = plt.subplots(figsize=(10, 6))

quarterly_spending.plot(
    kind="bar",
    ax=ax,
    color="teal"
)

ax.set_title("Quarterly Accounts Payable Spending")
ax.set_xlabel("Invoice Quarter")
ax.set_ylabel("Total Spending (Millions of Dollars)")

ax.yaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "quarterly_spending_analysis.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

#---10. Top 10% Largest Invoice Analysis---

# Calculate the largest 10% of invoices
invoice_cutoff = clean_df["amount"].quantile(0.90)

top_invoices = clean_df[
    clean_df["amount"] >= invoice_cutoff
]

# Calculate total value of largest invoices
top_invoice_total = top_invoices["amount"].sum()

# Calculate percentage of total accounts payable
top_invoice_percentage = (
    top_invoice_total / total_ap * 100
    if total_ap != 0 else 0
)

print("\nTop 10% Largest Invoice Analysis:")

print(
    f"90th Percentile Invoice Amount: "
    f"${invoice_cutoff:,.2f}"
)

print(
    f"Number of Largest Invoices: "
    f"{len(top_invoices)}"
)

print(
    f"Total Value of Largest Invoices: "
    f"${top_invoice_total:,.2f}"
)

print(
    f"Percentage of Total AP: "
    f"{top_invoice_percentage:.2f}%"
)

print("\nInterpretation:")

print(
    f"The largest 10% of invoices account for "
    f"{top_invoice_percentage:.2f}% of total accounts payable."
)

# Create top 10% invoice visualization
fig, ax = plt.subplots(figsize=(10, 5))

# Calculate remaining 90% of invoice spending
remaining_invoice_total = total_ap - top_invoice_total

# Create stacked horizontal bar
ax.barh(
    ["Total Accounts Payable"],
    [remaining_invoice_total],
    color="steelblue",
    label="Remaining 90% of Invoices"
)

ax.barh(
    ["Total Accounts Payable"],
    [top_invoice_total],
    left=[remaining_invoice_total],
    color="darkorange",
    label="Largest 10% of Invoices"
)

# Add percentage labels inside each section
ax.text(
    remaining_invoice_total / 2,
    0,
    f"{(remaining_invoice_total / total_ap) * 100:.2f}%"
    if total_ap != 0 else "0%",
    ha="center",
    va="center",
    color="white",
    fontweight="bold"
)

ax.text(
    remaining_invoice_total + top_invoice_total / 2,
    0,
    f"{top_invoice_percentage:.2f}%",
    ha="center",
    va="center",
    color="white",
    fontweight="bold"
)

ax.set_title(
    "Share of Accounts Payable from Largest 10% of Invoices"
)

ax.set_xlabel("Total Accounts Payable (Millions of Dollars)")
ax.set_ylabel("Invoice Group")

ax.xaxis.set_major_formatter(
    FuncFormatter(lambda x, pos: f"${x/1000000:.1f}M")
)

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.35),
    ncol=2
)

plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "top_10_percent_invoices.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nAccounts Payable Analysis Completed Successfully.")

#---11. Final Data Quality Verification---

print("\nFinal Data Quality Verification")

print(
    "Remaining exact duplicates:",
    clean_df.duplicated().sum()
)

print("\nRemaining missing values:")
print(clean_df.isnull().sum())

print(
    "\nRemaining invalid payment delays:",
    (clean_df["days_to_pay"] == 9999).sum()
)

print(
    "\nRemaining missing invoice dates:",
    clean_df["invoice_date"].isnull().sum()
)

print(
    "\nRemaining missing departments:",
    clean_df["department"].isnull().sum()
)

print("\nFinal cleaned dataset dimensions:")
print(clean_df.shape)

print("\nFinal data quality verification completed.")