import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
df=pd.read_csv('data.csv')
df.head()
print(df.head())
df = df.drop('Unnamed: 32', axis=1)
print(df.shape)
df['diagnosis']=df['diagnosis'].map({'M':1,'B':0})
X=df.drop(['diagnosis','id'], axis=1)
y=df['diagnosis']
print(X.shape)
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
Scalar=StandardScaler()
X_train = Scalar.fit_transform(X_train)
X_test=Scalar.transform(X_test)
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

cm=confusion_matrix(y_test, y_pred)
print(cm)
plt.imshow(cm)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.colorbar()
plt.title('Confusion Matrix')
plt.show()

print(classification_report(y_test, y_pred))



