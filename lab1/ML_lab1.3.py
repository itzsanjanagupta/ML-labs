import numpy as np
import matplotlib.pyplot as plt
x1 = np.linspace(-10, 10, 100)
y = 2*x1**2 + 3*x1 + 4
plt.plot(x1, y)
plt.xlabel("x1")
plt.ylabel("y")
plt.show()