import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("gradient_descent_data.csv")
X_sim = df["hours"].values
y_sim = df["score"].values
print(X_sim)
print(y_sim)
model = LinearRegression()
model.fit(X_sim.reshape(-1, 1), y_sim)
predictions = model.predict(X_sim.reshape(-1, 1))
print("Predictions:",predictions)
mse = mean_squared_error(y_sim, predictions)
print("Simulated Dataset MSE:", mse)
theta = np.zeros(2)
alpha = 0.00001
for i in range(1000):
    gradient_theta0 = 0
    gradient_theta1 = 0
    for j in range(len(X_sim)):
        prediction = theta[0] + X_sim[j] * theta[1]
        error = prediction - y_sim[j]
        gradient_theta0 = gradient_theta0 + error
        gradient_theta1 = gradient_theta1 + error * X_sim[j]
    gradient_theta0 = gradient_theta0 / len(X_sim)
    gradient_theta1 = gradient_theta1 / len(X_sim)
    theta[0] = theta[0] - alpha * gradient_theta0
    theta[1] = theta[1] - alpha * gradient_theta1
print("Gradient Descent theta:", theta)

california_housing = fetch_california_housing(as_frame=True)
X = california_housing.data
y = california_housing.target
print(X.head())
print(y.head())
print(X.shape)
print(y.shape)
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)
mse = mean_squared_error(y, predictions)
print("California Housing MSE:", mse)

X_cal = X["MedInc"].values
y_cal = y.values
theta = np.zeros(2)
alpha = 0.00001
for i in range(1000):
    gradient_theta0 = 0
    gradient_theta1 = 0
    for j in range(len(X_cal)):
        prediction = theta[0] + X_cal[j] * theta[1]
        error = prediction - y_cal[j]
        gradient_theta0 = gradient_theta0 + error
        gradient_theta1 = gradient_theta1 + error * X_cal[j]
    gradient_theta0 = gradient_theta0 / len(X_cal)
    gradient_theta1 = gradient_theta1 / len(X_cal)
    theta[0] = theta[0] - alpha * gradient_theta0
    theta[1] = theta[1] - alpha * gradient_theta1
print("California Housing Gradient Descent theta:", theta)
