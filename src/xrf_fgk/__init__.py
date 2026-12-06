"""PCA and regularized fuzzy Gustafson-Kessel analysis for MA-XRF."""
from ._gpu_config import apply_package_default
apply_package_default()
from ._version import __version__
from .pca import PCAResult, fit_pca
from .clustering import GKResult, fit_gk, memberships_from_squared_distances
from .embeddings import TsneResult, LaplacianResult, fit_tsne, fit_laplacian
from .pipeline import AnalysisResult, analyze_cube
from .io import save_analysis
from ._reporting import gpu_memory_report

__all__ = ['__version__', 'PCAResult', 'fit_pca', 'GKResult', 'fit_gk',
           'memberships_from_squared_distances', 'AnalysisResult', 'analyze_cube',
           'save_analysis', 'TsneResult', 'fit_tsne', 'LaplacianResult', 'fit_laplacian',
           'gpu_memory_report']
