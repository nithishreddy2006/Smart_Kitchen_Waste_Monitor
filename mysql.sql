USE smart_kitchen;
CREATE TABLE sales_waste (
    id INT AUTO_INCREMENT PRIMARY KEY,
    date DATE,
    item_name VARCHAR(100),
    quantity_sold INT,
    waste_generated FLOAT
);
CREATE TABLE IF NOT EXISTS weather (
    id INT AUTO_INCREMENT PRIMARY KEY,
    date DATE,
    temperature_c FLOAT,
    humidity_pct FLOAT
);
CREATE TABLE IF NOT EXISTS events (
    id INT AUTO_INCREMENT PRIMARY KEY,
    date DATE,
    event_type VARCHAR(100),
    traffic_multiplier FLOAT
);
SHOW TABLES;
