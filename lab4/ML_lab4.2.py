import numpy as np
import pandas as pd
df = pd.read_csv("gradient_descent_data.csv")
X = df["hours"].values
y = df["score"].values
theta = np.zeros(2)
alpha = 0.0001
for i in range(len(X)):
    x = X[i]
    actual = y[i]
    prediction = theta[0] + x * theta[1]
    error = prediction - actual
    gradient_theta0 = error
    gradient_theta1 = error * x
    theta[0] = theta[0] - alpha * gradient_theta0
    theta[1] = theta[1] - alpha * gradient_theta1
print("Final theta:", theta)