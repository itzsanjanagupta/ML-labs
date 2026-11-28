import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import MinMaxScaler
x = np.array([10,20,30,40,50])
x_min = np.min(x)
x_max = np.max(x)
x_normalised = (x-x_min)/(x_max-x_min)
mean = np.mean(x)
std = np.std(x)
x_standardised = (x-mean)/std
print(x)
print(x_normalised)
print(x_standardised)
df = pd.read_csv('sonar.xls')
print(df.head())
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
print(X .shape)
print(y .shape)
encoder = LabelEncoder()
y = encoder.fit_transform(y)
print(y)
model = LogisticRegression(max_iter=500)
scores = cross_val_score(model, X, y, cv=10)
print(scores)
print( scores.mean())
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
print(X.shape)
print(y.shape)
encoder = LabelEncoder()
y = encoder.fit_transform(y)
X_min = X.min()
X_max = X.max()
X_normalized = (X - X_min) / (X_max - X_min)
print(X_normalized.head())
model=LogisticRegression(max_iter=500)
scores_normalized = cross_val_score(model,X_normalized, y, cv=10)
print(scores_normalized)
print(scores_normalized.mean())
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled[:5])
model = LogisticRegression(max_iter=500)
scores_scaled = cross_val_score(model, X_scaled, y, cv=10)
print(scores_scaled)
print(scores_scaled.mean())


