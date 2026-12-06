"""Run after installing the package: python examples/synthetic_cube.py."""
import numpy as np
from xrf_fgk import analyze_cube, save_analysis


def synthetic_cube(seed=17):
    rng = np.random.default_rng(seed)
    energy = np.linspace(1, 20, 32)
    a = 5 + 80*np.exp(-((energy-6)/.7)**2)
    b = 5 + 60*np.exp(-((energy-12)/.9)**2)
    y, x = np.mgrid[:24, :32]
    mixture = (1 + np.tanh((x-16)/4))/2
    counts = rng.poisson((1-mixture[..., None])*a + mixture[..., None]*b)
    return counts, energy


if __name__ == '__main__':
    cube, energy = synthetic_cube()
    result = analyze_cube(cube, energy=energy, n_components=3, n_clusters=2, seed=17, max_iter=500)
    print(f'Converged: {result.clustering.converged}; iterations: {result.clustering.n_iter}')
    save_analysis(result, 'synthetic_analysis.npz', metadata={'source': 'synthetic', 'energy_unit': 'keV'})
