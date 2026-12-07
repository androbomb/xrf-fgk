"""Read-only reproductions against supplied source. Run with PYTHONPATH=<repo>/src."""
import json, tempfile, warnings
from pathlib import Path
import numpy as np
from xrf_fgk import analyze_cube, save_analysis, fit_tsne, fit_laplacian, fit_pca
from xrf_fgk.embeddings import (_pairwise_sq_distances, _conditional_probabilities,
                               _conditional_q, _kl_loss, _warn_if_large, _kl_gradient)

print('EXPORT')
cube=np.random.default_rng(42).poisson(20, (4,4,6))
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 r=analyze_cube(cube,n_components=2,n_clusters=2,normalize_intensity=True,normalize_channel=False,max_iter=3)
with tempfile.TemporaryDirectory() as d:
 p=save_analysis(r,Path(d)/'r.npz')
 with np.load(p,allow_pickle=False) as a:
  meta=json.loads(str(a['metadata_json']))
  print('actual flags:',r.pca.normalize_channel,r.pca.normalize_intensity)
  print('export flags:',{k:meta.get(k,'MISSING') for k in ['normalize_channel','normalize_intensity','batch_size']})

print('TSNE SCALE')
for scale in [1.,1e-9,1e9]:
 X=np.arange(6.)[:,None]*scale
 P=_conditional_probabilities(_pairwise_sq_distances(X,np),2.,np)
 r=fit_tsne(X,perplexity=2.,max_iter=10)
 print('scale',scale,'row sums',P.sum(1),'perplexities',np.exp(-(P*np.log(np.maximum(P,1e-300))).sum(1)),
       'converged',r.converged,'n_iter',r.n_iter,'final loss',r.final_loss)
 if scale==1e9:
  print('coordinates unchanged from random init:',np.array_equal(r.coordinates,np.random.default_rng(0).normal(0,1e-3,(6,2))))

print('TSNE NORMALIZATION AND FINAL LOSS')
X=np.random.default_rng(3).normal(size=(12,3))
P=_conditional_probabilities(_pairwise_sq_distances(X,np),6.,np)
Ps=(P+P.T)/(2*len(P))
r=fit_tsne(X,perplexity=6.,max_iter=1)
actual=_kl_loss(P,_conditional_q(r.coordinates,np)[0],np)
Y=np.random.default_rng(4).normal(size=(12,2)); q,yd2=_conditional_q(Y,np)
g=_kl_gradient(P,q,yd2,Y,np); gs=_kl_gradient(Ps,q,yd2,Y,np)
print('sum P:',P.sum(),'vs joint P:',Ps.sum(),'gradient ratio:',np.linalg.norm(g)/np.linalg.norm(gs))
print('reported final loss:',r.final_loss,'actual returned-coordinates loss:',actual)

print('LAPLACIAN ISOLATES')
X=np.arange(6.)[:,None]
r=fit_laplacian(X,bandwidth=.001)
print('accepted disconnected zero-weight graph:',r.eigenvalues,r.coordinates.tolist())

print('MEMORY WARNING')
with warnings.catch_warnings(record=True) as w:
 warnings.simplefilter('always'); _warn_if_large(20000,'t-SNE')
 print('warnings for recommended N=20000:',len(w),'single matrix GB:',20000**2*8/1e9,'N,N,2 residual GB:',20000**2*2*8/1e9)

print('ROW PCA VARIANCE')
p=fit_pca(np.tile([1.,2.,3.],(4,1)),2,normalize_channel=False)
print('reported explained variance:',p.explained_variance,'actual sample score variance:',p.scores.var(0,ddof=1))
