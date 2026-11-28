import pandas as pd
import numpy as np
data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "score": [25, 30, 38, 45, 52, 60, 68, 75, 82, 90]
}
df = pd.DataFrame(data)
df.to_csv("gradient_descent_data.csv", index=False)
print(df)
df=pd.read_csv("gradient_descent_data.csv")
X=df["hours"].values
y=df["score"].values
print(X)
print(y)
theta=np.zeros(2)
print(theta)
def hypothesis(X, theta):
    predictions = []
    for i in range(len(X)):
        prediction = theta[0] + X[i] * theta[1]
        predictions.append(prediction)
    return predictions
predictions=hypothesis(X, theta)
print(predictions)
def cost_function(predictions, y):
    total=0
    for i in range(len(y)):
        total=total+(predictions[i]-y)**2
        cost=total/(2*len(y))
        return cost
cost=cost_function(predictions, y)
print(cost)
def derivative(X,y,predictions):
    derivatives=[]
    total=0
    for i in range(len(X)):
        total=total+(predictions[i]-y[i])*X[i]
    derivative_theta1=total/len(X)
    derivatives.append(derivative_theta1)
    return derivatives
derivatives=derivative(X, y, predictions)
print(derivatives)

