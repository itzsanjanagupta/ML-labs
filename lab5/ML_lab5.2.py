import numpy as np
import matplotlib.pyplot as plt
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)
z=np.linspace(-10,10,100)
y_derivative = sigmoid_derivative(z)
plt.plot(z,y_derivative)
plt.xlabel('z')
plt.ylabel('y_derivative')
plt.title('Derivative of Sigmoid Function')
plt.grid()
plt.show()
