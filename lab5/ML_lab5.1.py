import numpy as np
import matplotlib.pyplot as plt
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
z=np.linspace(-10,10,100)
y=sigmoid(z)
plt.plot(z,y)
plt.xlabel('z')
plt.ylabel('y')
plt.title('sigmoid function')
plt.grid()
plt.show()