import pandas as pd
import numpy as np
df = pd.read_csv("simulated_data_multiple_linear_regression_for_ML.csv")
X = df[['age', 'BMI', 'BP', 'blood_sugar', 'Gender']]
y = df['disease_score_fluct']
X.insert(0,'intercept',1)
X=X.values
y=y.values
print(X)
print(y)
def hypothesis(X, theta):
    predictions = []
    for i in range(len(X)):
        total = 0
        for j in range(len(X[i])):
            total = total + X[i][j] * theta[j]
        predictions.append(total)
    return predictions
theta=np.zeros(6)
predictions = hypothesis(X, theta)
print(predictions)
def cost_function(predictions, y):
    total = 0
    for i in range(len(y)):
        total = total + (predictions[i] - y[i]) ** 2
    cost = total / (2 * len(y))
    return cost
cost = cost_function(predictions, y)
print(cost)
def derivative(X,y,predictions):
    derivatives=[]
    for j in range(len(X[0])):
        total = 0
        for i in range(len(X)):
            total = total +(predictions[i] - y[i]) * X[i][j]
        derivative_value = total / len(X)
        derivatives.append(derivative_value)
    return derivatives
derivatives=derivative(X,y,predictions)
print(derivatives)
alpha=0.00001
for i in range(len(theta)):
    theta[i]=theta[i]-alpha*derivatives[i]
print("updated theta:",theta)

alpha=0.00001
for step in range(10):
    predictions = hypothesis(X, theta)
    derivatives = derivative(X,y,predictions)
for i in range(len(theta)):
    theta[i]=theta[i]-alpha*derivatives[i]
print("final theta:",theta)
predictions = hypothesis(X, theta)
final_cost=cost_function(predictions, y)
print("final cost:",final_cost)
