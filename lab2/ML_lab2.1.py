import numpy as np
x= np.array([
    [1, 0, 2],
    [0, 1, 1],
    [2, 1, 0],
    [1, 1, 1],
    [0, 2, 1]
])
mean=np.mean(x,axis=0)
x_centered=x-mean
covar=(x_centered.T @ x_centered)/(x.shape[0]-1)
print(covar)