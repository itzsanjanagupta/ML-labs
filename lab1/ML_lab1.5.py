import numpy as np
import matplotlib.pyplot as plt
x1 = np.linspace(-10, 10, 100)
y = x1**2
plt.plot(x1, y)
plt.xlabel("x1")
plt.ylabel("y")
plt.show()
x1 = [-5, -3, 0, 3, 5]
for x in x1:
    derivative= 2*x
    print("x1 =", x, "derivative =", derivative)