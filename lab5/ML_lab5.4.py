import numpy as np
x = np.array([3, 4])
l1 = np.sum(np.abs(x))
print("L1 Norm:", l1)
l2 = np.sqrt(np.sum(x**2))
print("L2 Norm:", l2)
l_inf = np.max(np.abs(x))
print("L-infinity Norm:", l_inf)
x_normalized = x / l2
print("Normalized vector:", x_normalized)