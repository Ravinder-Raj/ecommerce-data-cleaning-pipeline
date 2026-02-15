import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# ============================================================
# STEP 1 — DATA GENERATION
# ============================================================

print("""
============================================================
E-COMMERCE DATA CLEANING PIPELINE
============================================================

DATA ISSUES INTRODUCED:
✔ Missing values
✔ Duplicate records
✔ Inconsistent text formats
✔ Mixed date formats
✔ Potential outliers
============================================================
""")

data = {
    'order_id': range(1, 501),
    'customer_email': np.random.choice(
        ['john@email.com', 'sara@email.com', 'mike@email.com', None],
        500
    ),
    'product_name': np.random.choice(
        ['laptop', 'Laptop ', 'LAPTOP', 'Mouse', 'mouse', 'keyboard'],
        500
    ),
    'product_category': np.random.choice(
        ['Electronics', 'electronics', None, 'Accessories'],
        500
    ),
    'quantity': np.random.randint(1, 100, 500),
    'price': np.random.uniform(10, 2000, 500),
    'discount': np.random.choice([0, 5, 10, 15, None], 500),
    'order_date': [
        datetime(2024, 10, 1) + timedelta(days=int(x))
        for x in np.random.randint(0, 90, 500)
    ]
}

df = pd.DataFrame(data)

# Add duplicates
df = pd.concat([df, df.sample(75)], ignore_index=True)

# Introduce date format issues
df.loc[0:50, 'order_date'] = df.loc[0:50, 'order_date'].astype(str)

# ============================================================
# BASELINE METRICS
# ============================================================

initial_shape = df.shape
initial_missing = df.isna().sum().sum()

print("Initial Dataset Shape:", initial_shape)

print("\nMissing Values BEFORE Cleaning:")
print(df.isna().sum())

# ============================================================
# TASK A — MISSING VALUES
# ============================================================

print("""
------------------------------------------------------------
TASK A: MISSING VALUE TREATMENT
------------------------------------------------------------
✔ Fill customer_email with default placeholder
✔ Fill discount using median
✔ Forward fill product_category
------------------------------------------------------------
""")

df["customer_email"] = df["customer_email"].fillna("unknown@quickcart.com")
df["discount"] = df["discount"].fillna(df["discount"].median())
df["product_category"] = df["product_category"].ffill()

print("Missing Values AFTER Cleaning:")
print(df.isna().sum())

# ============================================================
# TASK B — DUPLICATE REMOVAL
# ============================================================

print("""
------------------------------------------------------------
TASK B: DUPLICATE REMOVAL
------------------------------------------------------------
✔ Detect duplicates based on order_id
✔ Keep first occurrence
------------------------------------------------------------
""")

before_dupes = len(df)

df = df.drop_duplicates(subset=["order_id"], keep="first")

after_dupes = len(df)
duplicates_removed = before_dupes - after_dupes

print("Rows BEFORE:", before_dupes)
print("Rows AFTER :", after_dupes)

# ============================================================
# TASK C — STRING CLEANING
# ============================================================

print("""
------------------------------------------------------------
TASK C: STRING STANDARDIZATION
------------------------------------------------------------
✔ product_name → lowercase + strip spaces
✔ product_category → title case
------------------------------------------------------------
""")

print("Unique BEFORE Cleaning:")
print("Product Name:", df["product_name"].nunique())
print("Product Category:", df["product_category"].nunique())

df["product_name"] = df["product_name"].str.lower().str.strip()
df["product_category"] = df["product_category"].str.title().str.strip()

print("Unique AFTER Cleaning:")
print("Product Name:", df["product_name"].nunique())
print("Product Category:", df["product_category"].nunique())

# ============================================================
# TASK D — DATETIME FEATURES
# ============================================================

print("""
------------------------------------------------------------
TASK D: DATETIME FEATURE ENGINEERING
------------------------------------------------------------
Extract:
✔ Year, Month, Day, Quarter
✔ Day of Week (Monday = 0)
✔ Days Since First Order
------------------------------------------------------------
""")

df["order_date"] = pd.to_datetime(df["order_date"])

df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["day"] = df["order_date"].dt.day
df["quarter"] = df["order_date"].dt.quarter
df["day_of_week"] = df["order_date"].dt.weekday

first_order_date = df["order_date"].min()
df["days_since_first_order"] = (df["order_date"] - first_order_date).dt.days

# ============================================================
# TASK E — OUTLIER TREATMENT
# ============================================================

print("""
------------------------------------------------------------
TASK E: OUTLIER DETECTION & CAPPING (IQR METHOD)
------------------------------------------------------------
✔ Detect outliers in quantity & price
✔ Cap using statistical bounds
------------------------------------------------------------
""")

outlier_summary = {}

for col in ["quantity", "price"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_summary[col] = outliers

    print(f"{col.upper()} Outliers Found:", outliers)

    df[col] = df[col].clip(lower, upper)

# ============================================================
# FINAL CLEANING REPORT
# ============================================================

final_shape = df.shape
final_missing = df.isna().sum().sum()

print("""

============================================================
CLEANING REPORT
============================================================
""")

print(f"1. Shape: Before {initial_shape} → After {final_shape}")

print(f"2. Missing Values: Before {initial_missing} → After {final_missing}")

print(f"3. Duplicates Removed: {duplicates_removed} rows")

print("4. Date Features Added: 6 new columns")

print(f"5. Outliers Capped: {outlier_summary['quantity']} in quantity, "
      f"{outlier_summary['price']} in price")

print("\nPipeline Execution Complete ✔")
