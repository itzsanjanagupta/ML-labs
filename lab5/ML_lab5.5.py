import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
df = pd.read_csv('data.csv')
print(df.head())
df = df.drop(labels='Unnamed: 32', axis=1)
df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})
X = df.drop(labels=['diagnosis', 'id'], axis=1)
y = df['diagnosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
LogisticRegression(penalty='l2')
ridge_model = LogisticRegression(penalty='l2', max_iter=500)
ridge_model.fit(X_train, y_train)
ridge_pred = ridge_model.predict(X_test)
ridge_accuracy = accuracy_score(y_test, ridge_pred)
print("Ridge Accuracy:", ridge_accuracy)
lasso_model = LogisticRegression( penalty='l1',solver='liblinear', max_iter=500)
lasso_model.fit(X_train, y_train)
lasso_pred = lasso_model.predict(X_test)
lasso_accuracy = accuracy_score(y_test, lasso_pred)
print("Lasso Accuracy:", lasso_accuracy)