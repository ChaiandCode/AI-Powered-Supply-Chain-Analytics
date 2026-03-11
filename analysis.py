import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("supply_chain_data.csv")

# Show first rows
print(df.head())

# Show dataset information
print(df.info())

# -----------------------------
# Sales Analysis
# -----------------------------

# Total revenue
total_revenue = df["Revenue generated"].sum()
print("Total Revenue:", total_revenue)

# Total products sold
total_products_sold = df["Number of products sold"].sum()
print("Total Products Sold:", total_products_sold)

# Sales by product type
sales_by_product = df.groupby("Product type")["Number of products sold"].sum()

print("\nSales by Product Type:")
print(sales_by_product)

# Sales chart
sales_by_product.plot(kind="bar")

plt.title("Total Sales by Product Type")
plt.xlabel("Product Type")
plt.ylabel("Units Sold")

plt.show()


# -----------------------------
# Inventory Risk Detection
# -----------------------------

low_stock = df[df["Stock levels"] < 50]

print("\nProducts at Risk of Stockout:")
print(low_stock[["SKU", "Product type", "Stock levels"]])

# Count low stock items
low_stock_counts = low_stock["Product type"].value_counts()

print("\nLow Stock Count by Product Type:")
print(low_stock_counts)

# Chart
low_stock_counts.plot(kind="bar")

plt.title("Low Stock Products by Category")
plt.xlabel("Product Type")
plt.ylabel("Number of Low Stock Products")

plt.show()


# -----------------------------
# Logistics Performance Analysis
# -----------------------------

shipping_performance = df.groupby("Shipping carriers")["Shipping times"].mean()

print("\nAverage Shipping Time by Carrier:")
print(shipping_performance)

shipping_performance.plot(kind="bar")

plt.title("Average Shipping Time by Carrier")
plt.xlabel("Shipping Carrier")
plt.ylabel("Average Shipping Time")

plt.show()


# -----------------------------
# Transportation Mode Analysis
# -----------------------------

transport_mode = df["Transportation modes"].value_counts()

print("\nTransportation Mode Usage:")
print(transport_mode)

transport_mode.plot(kind="pie", autopct="%1.1f%%")

plt.title("Transportation Mode Distribution")
plt.ylabel("")

plt.show()


# -----------------------------
# Transportation Cost Analysis
# -----------------------------

cost_by_transport = df.groupby("Transportation modes")["Costs"].mean()

print("\nAverage Transportation Cost by Mode:")
print(cost_by_transport)

cost_by_transport.plot(kind="bar")

plt.title("Average Transportation Cost by Mode")
plt.xlabel("Transportation Mode")
plt.ylabel("Average Cost")

plt.show()


# -----------------------------
# Supplier Performance Analysis
# -----------------------------

supplier_performance = df.groupby("Supplier name")["Lead times"].mean()

print("\nAverage Supplier Lead Time:")
print(supplier_performance)

supplier_performance.plot(kind="bar")

plt.title("Average Supplier Lead Time")
plt.xlabel("Supplier")
plt.ylabel("Lead Time")

plt.show()


# -----------------------------
# Demand Prediction (Machine Learning)
# -----------------------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Select features (inputs)
X = df[["Price", "Stock levels", "Lead times", "Shipping times"]]

# Target variable (what we want to predict)
y = df["Number of products sold"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict sales
predictions = model.predict(X_test)

print("\nPredicted Demand (first 10 predictions):")
print(predictions[:10])


from sklearn.metrics import mean_absolute_error, r2_score

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# -----------------------------
# Automated Supply Chain Alerts
# -----------------------------

print("\nSUPPLY CHAIN ALERT SYSTEM")

# Low stock alert
critical_stock = df[df["Stock levels"] < 30]

if len(critical_stock) > 0:
    print("ALERT: Some products have critically low stock!")
    print(critical_stock[["SKU", "Product type", "Stock levels"]])
else:
    print("Stock levels are healthy.")


# Slow shipping carrier alert
slow_carrier = shipping_performance.idxmax()
slow_time = shipping_performance.max()

print(f"ALERT: {slow_carrier} has the slowest shipping time ({slow_time:.2f} days)")


# Cheapest transportation mode
cheapest_transport = cost_by_transport.idxmin()
cheapest_cost = cost_by_transport.min()

print(f"INFO: Cheapest transport mode is {cheapest_transport} with average cost {cheapest_cost:.2f}")

