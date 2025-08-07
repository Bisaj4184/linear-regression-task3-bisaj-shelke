import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv('house_prices_sample.csv')

# Simple Linear Regression: Predict price from 'sqft_living'
X = df[['sqft_living']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

print("Simple Linear Regression:")
print(f"Intercept: {lr.intercept_:.2f}")
print(f"Coefficient for sqft_living: {lr.coef_[0]:.2f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R^2: {r2_score(y_test, y_pred):.2f}")

# Plot regression
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel('sqft_living')
plt.ylabel('price')
plt.title('Simple Linear Regression')
plt.legend()
plt.show()

# Multiple Linear Regression: Predict price from several features
features = ['sqft_living', 'bedrooms', 'bathrooms']
X_multi = df[features]
y_multi = df['price']

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

lr_multi = LinearRegression()
lr_multi.fit(X_train_m, y_train_m)

y_pred_m = lr_multi.predict(X_test_m)

print("\nMultiple Linear Regression:")
print(f"Intercept: {lr_multi.intercept_:.2f}")
for feat, coef in zip(features, lr_multi.coef_):
    print(f"Coefficient for {feat}: {coef:.2f}")
print(f"MAE: {mean_absolute_error(y_test_m, y_pred_m):.2f}")
print(f"MSE: {mean_squared_error(y_test_m, y_pred_m):.2f}")
print(f"R^2: {r2_score(y_test_m, y_pred_m):.2f}")