import mlx.nn as nn
g = nn.GELU(approx='tanh')
print('GELU tanh works')
print('GELU:', g)
