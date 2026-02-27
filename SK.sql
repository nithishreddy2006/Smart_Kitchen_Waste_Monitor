USE smart_kitchen;
CREATE TABLE sales_waste (
    id INT AUTO_INCREMENT PRIMARY KEY,
    date DATE,
    item_name VARCHAR(100),
    quantity_sold INT,
    waste_generated FLOAT
);