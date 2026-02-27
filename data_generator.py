"""
Smart Kitchen Waste Monitor
===========================
Module 1: Synthetic Data Generator
Generates 12 months of realistic restaurant sales, weather, events & waste data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
MENU_ITEMS = {
    "lettuce":      {"shelf_days": 3,  "base_daily_use_kg": 8,  "cost_per_kg": 2.5,  "category": "vegetable"},
    "tomatoes":     {"shelf_days": 5,  "base_daily_use_kg": 6,  "cost_per_kg": 3.0,  "category": "vegetable"},
    "chicken":      {"shelf_days": 2,  "base_daily_use_kg": 12, "cost_per_kg": 8.0,  "category": "protein"},
    "salmon":       {"shelf_days": 2,  "base_daily_use_kg": 5,  "cost_per_kg": 18.0, "category": "protein"},
    "bread":        {"shelf_days": 2,  "base_daily_use_kg": 10, "cost_per_kg": 1.5,  "category": "bakery"},
    "cheese":       {"shelf_days": 14, "base_daily_use_kg": 4,  "cost_per_kg": 12.0, "category": "dairy"},
    "milk":         {"shelf_days": 5,  "base_daily_use_kg": 8,  "cost_per_kg": 1.2,  "category": "dairy"},
    "mushrooms":    {"shelf_days": 4,  "base_daily_use_kg": 3,  "cost_per_kg": 6.0,  "category": "vegetable"},
    "beef":         {"shelf_days": 3,  "base_daily_use_kg": 9,  "cost_per_kg": 15.0, "category": "protein"},
    "herbs":        {"shelf_days": 4,  "base_daily_use_kg": 1,  "cost_per_kg": 20.0, "category": "vegetable"},
}

START_DATE = datetime(2024, 1, 1)
END_DATE   = datetime(2024, 12, 31)


def generate_weather(dates):
    """Simulate realistic seasonal weather for a mid-latitude city."""
    records = []
    for d in dates:
        day_of_year = d.timetuple().tm_yday
        # Temperature: seasonal sine wave (hot summer, cold winter)
        base_temp = 15 + 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        temp = base_temp + np.random.normal(0, 3)

        # Rain probability: higher in autumn/spring
        rain_prob = 0.25 + 0.15 * np.sin(2 * np.pi * (day_of_year - 30) / 365)
        is_raining = np.random.random() < rain_prob
        rainfall_mm = np.random.exponential(8) if is_raining else 0

        records.append({
            "date": d.date(),
            "temperature_c": round(temp, 1),
            "rainfall_mm": round(rainfall_mm, 1),
            "is_rainy": int(is_raining),
            "humidity_pct": round(np.random.uniform(40, 90), 1),
        })
    return pd.DataFrame(records)


def generate_events(dates):
    """Simulate local events that affect restaurant foot traffic."""
    events = []
    # Fixed annual events
    fixed_events = [
        ("2024-01-01", "New Year's Day", 0.4),
        ("2024-02-14", "Valentine's Day", 1.8),
        ("2024-03-17", "St Patrick's Day", 1.5),
        ("2024-05-01", "Labor Day Holiday", 0.6),
        ("2024-06-21", "Summer Festival", 1.6),
        ("2024-07-04", "Independence Day", 0.5),
        ("2024-08-10", "Food Festival", 1.9),
        ("2024-08-11", "Food Festival", 1.7),
        ("2024-10-31", "Halloween", 1.3),
        ("2024-11-28", "Thanksgiving", 0.3),
        ("2024-12-24", "Christmas Eve", 1.4),
        ("2024-12-25", "Christmas Day", 0.2),
        ("2024-12-31", "New Year's Eve", 2.0),
    ]

    event_map = {}
    for date_str, name, multiplier in fixed_events:
        event_map[date_str] = (name, multiplier)

    # Random sports/concert events (~2 per month)
    sport_events = []
    for month in range(1, 13):
        for _ in range(2):
            day = np.random.randint(1, 28)
            try:
                d = datetime(2024, month, day)
                key = d.strftime("%Y-%m-%d")
                if key not in event_map:
                    event_map[key] = ("Local Sports/Concert", np.random.uniform(1.2, 1.6))
            except:
                pass

    records = []
    for d in dates:
        key = d.strftime("%Y-%m-%d")
        if key in event_map:
            name, mult = event_map[key]
            records.append({"date": d.date(), "event_name": name,
                            "traffic_multiplier": mult, "has_event": 1})
        else:
            records.append({"date": d.date(), "event_name": "None",
                            "traffic_multiplier": 1.0, "has_event": 0})
    return pd.DataFrame(records)


def generate_sales_and_waste(dates, weather_df, events_df):
    """Generate daily sales and waste per item based on weather + events."""
    weather_map = weather_df.set_index("date").to_dict("index")
    event_map   = events_df.set_index("date").to_dict("index")

    all_records = []
    for d in dates:
        date_key = d.date()
        w = weather_map.get(date_key, {})
        e = event_map.get(date_key, {})

        # Base traffic modifiers
        dow           = d.weekday()   # 0=Mon … 6=Sun
        is_weekend    = int(dow >= 5)
        weekend_boost = 1.4 if is_weekend else 1.0
        rain_penalty  = 0.75 if w.get("is_rainy", 0) else 1.0
        event_mult    = e.get("traffic_multiplier", 1.0)
        temp_effect   = 1.0 + 0.02 * (w.get("temperature_c", 15) - 15)  # hotter = more drinks/salads
        traffic_mult  = weekend_boost * rain_penalty * event_mult * temp_effect

        for item, cfg in MENU_ITEMS.items():
            base_use = cfg["base_daily_use_kg"]
            # Item-specific weather sensitivity
            if cfg["category"] == "vegetable":
                sensitivity = temp_effect * 1.1  # salads sell more in heat
            elif cfg["category"] == "protein":
                sensitivity = rain_penalty * 0.9  # stays more stable
            else:
                sensitivity = 1.0

            actual_demand = base_use * weekend_boost * event_mult * sensitivity
            actual_demand = max(0, np.random.normal(actual_demand, actual_demand * 0.12))

            # How much was ordered (manager's imperfect guess)
            order_noise = np.random.normal(1.05, 0.15)  # tend to over-order by 5%
            ordered_kg  = max(0, actual_demand * order_noise)

            # Waste = ordered - used, constrained to [0, ordered]
            waste_kg = max(0, ordered_kg - actual_demand)
            # Extra spoilage for short shelf-life items
            if cfg["shelf_days"] <= 2:
                waste_kg *= np.random.uniform(1.0, 1.3)
            waste_kg = min(waste_kg, ordered_kg)

            waste_cost = round(waste_kg * cfg["cost_per_kg"], 2)

            all_records.append({
                "date":             date_key,
                "day_of_week":      dow,
                "is_weekend":       is_weekend,
                "month":            d.month,
                "week_of_year":     d.isocalendar()[1],
                "item":             item,
                "category":         cfg["category"],
                "shelf_days":       cfg["shelf_days"],
                "ordered_kg":       round(ordered_kg, 3),
                "used_kg":          round(actual_demand, 3),
                "waste_kg":         round(waste_kg, 3),
                "waste_cost_usd":   waste_cost,
                "temperature_c":    w.get("temperature_c", 15),
                "rainfall_mm":      w.get("rainfall_mm", 0),
                "is_rainy":         w.get("is_rainy", 0),
                "humidity_pct":     w.get("humidity_pct", 60),
                "has_event":        e.get("has_event", 0),
                "event_name":       e.get("event_name", "None"),
                "traffic_multiplier": e.get("traffic_multiplier", 1.0),
            })

    return pd.DataFrame(all_records)


def generate_all(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    dates = [START_DATE + timedelta(days=i)
             for i in range((END_DATE - START_DATE).days + 1)]

    print("⏳ Generating weather data...")
    weather_df = generate_weather(dates)
    weather_df.to_csv(f"{output_dir}/weather.csv", index=False)

    print("⏳ Generating events data...")
    events_df = generate_events(dates)
    events_df.to_csv(f"{output_dir}/events.csv", index=False)

    print("⏳ Generating sales & waste data...")
    sales_df = generate_sales_and_waste(dates, weather_df, events_df)
    sales_df.to_csv(f"{output_dir}/sales_waste.csv", index=False)

    print(f"✅ Data generated: {len(sales_df)} records across {len(MENU_ITEMS)} items")
    print(f"   Total waste cost in dataset: ${sales_df['waste_cost_usd'].sum():,.2f}")
    return sales_df, weather_df, events_df


if __name__ == "__main__":
    generate_all("data")
