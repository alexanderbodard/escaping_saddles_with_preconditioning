import numpy as np
import matplotlib.pyplot as plt

global L
global gamma
global barL

from utils import *

def octopus_f(x):
    return eval_f(x)

def grad_octopus(x):
    return get_grad_f(x)

def run_gd_trajectory(f, grad_f, x0, lr=1.0, max_iters=2000):
    x = x0.copy()
    traj = []
    for t in range(max_iters):
        traj.append(f(x))
        grad = grad_f(x)
        x -= lr * grad
    return traj

def run_cosh_gd_trajectory(f, grad_f, x0, lr=1.0, max_iters=2000):
    x = x0.copy()
    traj = []
    for t in range(max_iters):
        traj.append(f(x))
        grad = grad_f(x)
        if np.linalg.norm(grad) > 1e-12:
            x -= lr * np.arcsinh(barL * np.linalg.norm(grad)) * grad / np.linalg.norm(grad)
    return traj

def run_pgd_trajectory(f, grad_f, x0, lr=1.0, max_iters=2000,
                       gthres= gamma * np.e / 100, r=np.e / 100, perturb_every=1):
    x = x0.copy()
    traj = []
    for t in range(max_iters):
        traj.append(f(x))
        grad = grad_f(x)
        if t % perturb_every == 0 and np.linalg.norm(grad) <= gthres:
            x += r * np.random.randn(*x.shape)
        x -= lr * grad
    return traj

def run_cosh_pgd_trajectory(f, grad_f, x0, lr=1.0, max_iters=2000,
                       gthres= gamma * np.e / 100, r=np.e / 100, perturb_every=1):
    x = x0.copy()
    traj = []
    for t in range(max_iters):
        traj.append(f(x))
        grad = grad_f(x)
        if t % perturb_every == 0 and np.sqrt(np.square(np.linalg.norm(grad)) / np.square(barL) + 1) - 1 <= gthres:
            x += r * np.random.randn(*x.shape)
        if np.linalg.norm(grad) > 1e-12:
            x -= lr * np.arcsinh(barL * np.linalg.norm(grad)) * grad / np.linalg.norm(grad)
    return traj

# Plotting objective vs epoch for d=5 and d=10
for L in [1, 1.5, 2, 3]:
    for d in [5, 10, 20]:
        barL = L
        gamma = 1
        # x0 = np.zeros(d)
        x0 = np.random.rand(d)
        maxiter = 1000 if d == 5 else 2000 
        traj_gd = run_gd_trajectory(octopus_f, grad_octopus, x0, lr = 1. / (4 * L), max_iters = maxiter)
        traj_cosh_gd = run_cosh_gd_trajectory(octopus_f, grad_octopus, x0, lr = 1. / (4 * L), max_iters = maxiter)
        traj_pgd = run_pgd_trajectory(octopus_f, grad_octopus, x0, lr = 1. / (4 * L), max_iters = maxiter)
        traj_cosh_pgd = run_cosh_pgd_trajectory(octopus_f, grad_octopus, x0, lr = 1. / (4 * L), max_iters = maxiter)

        plt.figure(figsize=(8,5))
        plt.plot(traj_gd, label=f'GD (d={d})', linewidth=8)
        # plt.plot(traj_cosh_gd, label=f'Cosh-GD (d={d})', linewidth=8)
        plt.plot(traj_pgd, label=f'PGD (d={d})', linewidth=8)
        plt.plot(traj_cosh_pgd, label=f'Cosh-PGD (d={d})', linewidth=8)
        plt.xlabel('Epochs', fontsize=27)
        plt.ylabel('Objective Value', fontsize=27)

        plt.tick_params(axis='both', which='major', labelsize=23)
        plt.tick_params(axis='both', which='minor', labelsize=23)
        
        plt.title(f'n = {d}, L = {L}', fontsize=30)
        # plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(f"figures/octopus_{d}_{L}.pdf")
        plt.show()
