"""
Smart Kitchen Waste Monitor — Main Runner
Run this to generate data, train the model, and produce all reports.
"""
import os
import sys
import json
import pandas as pd
import numpy as np
import mysql.connector

# Connect to MySQL
db = mysql.connector.connect(
    host="127.0.0.1",
    user="root",
    password="12345",  
    database="smart_kitchen"
)

cursor = db.cursor()
import mysql.connector

db = mysql.connector.connect(
    host="127.0.0.1",
    user="root",
    password="12345",
    database="smart_kitchen"
)

# ✅ METHOD 2 CHECK
cursor = db.cursor()
cursor.execute("SHOW TABLES")
tables = cursor.fetchall()
print("Tables in database:", tables)
print("✅ Connected to MySQL database")
sys.path.insert(0, "/home/claude/smart_kitchen")

from data_generator import generate_all
from agent import WastePredictionAgent, build_features, recommend_orders, \
                  compute_impact_report, FEATURE_COLS, ITEM_CONFIG

# ── 1. Generate data ──────────────────────────────────────────────────────────
print("="*60)
print("  🍽️  SMART KITCHEN WASTE MONITOR — DEMO RUN")
print("="*60)

df, weather_df, events_df = generate_all("data")

# ── 2. Train agent ────────────────────────────────────────────────────────────
agent = WastePredictionAgent()
agent.train(df)
agent.save("models")

# ── 3. Simulate a "tomorrow" prediction ──────────────────────────────────────
featured = build_features(df)
# Use the last available day as "tomorrow"
last_date = featured["date"].max()
tomorrow_features = featured[featured["date"] == last_date].copy()

print("\n\n📅 ORDER RECOMMENDATIONS FOR TOMORROW")
print(f"   Based on date: {last_date}")
print("-"*65)

orders_df = recommend_orders(agent, tomorrow_features, safety_buffer=0.10)
print(orders_df[["item","waste_risk","predicted_waste_kg",
                  "recommended_order_kg","potential_savings_usd"]].to_string(index=False))

orders_df.to_csv("reports/order_recommendations.csv", index=False)

# ── 4. Impact report ─────────────────────────────────────────────────────────
results_df, summary = compute_impact_report(df, agent, "reports")

# ── 5. Feature importance summary ────────────────────────────────────────────
print("\n\n🔑 TOP DRIVERS OF FOOD WASTE (averaged across items)")
print("-"*50)
all_importance = pd.DataFrame(agent.feature_importance).T.mean()
top_features = all_importance.sort_values(ascending=False).head(8)
for feat, imp in top_features.items():
    bar = "█" * int(imp * 200)
    print(f"  {feat:22s} {bar} {imp:.3f}")

print("\n\n✅ All outputs saved to:")
print("   data/           → sales_waste.csv, weather.csv, events.csv")
print("   models/         → agent.pkl, metrics.json")
print("   reports/        → impact_report.csv, order_recommendations.csv, summary.json")
