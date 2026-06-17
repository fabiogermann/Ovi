import numpy as np
np.savez('/home/hermes/.hermes/kanban/workspaces/t_00bd3570/oracle.npz',
         weights=np.ones((2, 3, 64)), bias=np.array([1.0, 2.0, 3.0]))
o = np.load('/home/hermes/.hermes/kanban/workspaces/t_00bd3570/oracle.npz')
noisy_w = o['weights'] + 1e-6 * np.random.default_rng(0).random(o['weights'].shape).astype(np.float32)
noisy_b = o['bias'] + 1e-7
np.savez('/home/hermes/.hermes/kanban/workspaces/t_00bd3570/candidate.npz',
         weights=noisy_w, bias=noisy_b)
print("npz files created")