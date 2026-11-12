import numpy as np
points = [[1, 2, 3],
          [2, 1, 4],
          [0, 3, 2]]
gradient = np.array([2, 3, 3])
for point in points:
    print("Point =", point)
    print("Gradient =", gradient)
