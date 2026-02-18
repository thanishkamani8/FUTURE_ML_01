"""
Sales Forecasting Using Linear Regression

This script loads historical sales data,
aggregates it monthly,
trains a Linear Regression model,
and forecasts the next 6 months.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ===============================
# 1️⃣ Load Dataset
# ===============================
data = pd.read_csv("train.csv")

print("First 5 rows of dataset:")
print(data.head())


# ===============================
# 2️⃣ Data Preprocessing
# ===============================
data['Order Date'] = pd.to_datetime(data['Order Date'], dayfirst=True)

# Set date as index for resampling
data.set_index('Order Date', inplace=True)

# Aggregate monthly sales
monthly_sales = data['Sales'].resample('M').sum().reset_index()

# Create Month Number feature
monthly_sales['Month_Number'] = range(len(monthly_sales))


# ===============================
# 3️⃣ Feature & Target Selection
# ===============================
X = monthly_sales[['Month_Number']]
y = monthly_sales['Sales']


# ===============================
# 4️⃣ Train-Test Split (Time Series)
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)


# ===============================
# 5️⃣ Model Training
# ===============================
model = LinearRegression()
model.fit(X_train, y_train)


# ===============================
# 6️⃣ Predictions
# ===============================
predictions = model.predict(X_test)


# ===============================
# 7️⃣ Model Evaluation
# ===============================
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print("\n===== Model Evaluation =====")
print(f"Mean Absolute Error (MAE): {mae:,.2f}")
print(f"Mean Squared Error (MSE): {mse:,.2f}")


# ===============================
# 8️⃣ Future 6 Months Forecast
# ===============================
future_months = 6
last_month_number = monthly_sales['Month_Number'].iloc[-1]

future_X = pd.DataFrame({
    'Month_Number': range(
        last_month_number + 1,
        last_month_number + future_months + 1
    )
})

future_predictions = model.predict(future_X)

# Generate future dates
last_date = monthly_sales['Order Date'].iloc[-1]
future_dates = pd.date_range(
    start=last_date,
    periods=future_months + 1,
    freq='M'
)[1:]


# ===============================
# 9️⃣ Plot Graph
# ===============================
plt.figure(figsize=(12,6))

# Training Data
plt.plot(
    monthly_sales['Order Date'][:len(y_train)],
    y_train,
    label='Training Data'
)

# Actual Test Data
plt.plot(
    monthly_sales['Order Date'][len(y_train):],
    y_test,
    label='Actual Sales'
)

# Predicted Test Data
plt.plot(
    monthly_sales['Order Date'][len(y_train):],
    predictions,
    label='Predicted Sales'
)

# Future Forecast
plt.plot(
    future_dates,
    future_predictions,
    linestyle='--',
    label='Future Forecast (Next 6 Months)'
)

plt.xlabel("Date")
plt.ylabel("Monthly Revenue")
plt.title("Monthly Revenue Forecasting using Linear Regression")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# ✅ Save Plot (Professional Step)
plt.savefig("sales_forecast.png", dpi=300)

plt.show()


# ===============================
# 🔮 Print Future Forecast
# ===============================
print("\n===== Future 6 Months Sales Forecast =====")
for i, value in enumerate(future_predictions, 1):
    print(f"Month {i}: ₹ {value:,.2f}")


# ===============================
# 🧠 Business Insight
# ===============================
if future_predictions[-1] > future_predictions[0]:
    print("\nBusiness Insight: Sales trend indicates potential growth in upcoming months.")
else:
    print("\nBusiness Insight: Sales trend indicates possible slowdown. Strategic planning recommended.")
