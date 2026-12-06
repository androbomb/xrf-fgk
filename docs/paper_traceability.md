# Source and method traceability

Sources: private reference/paper.tex and paper.pdf, plus legacy_code.zip and the original
agent_template.zip. Exact source names, byte counts and SHA256 hashes are in the private
reference/manifest.json. The original files were not edited.

| Source statement / implementation | Draft behavior | Evidence or outstanding decision |
| --- | --- | --- |
| TeX L236: H,W,D -> N,D -> N,K -> H,W,K | explicit mask-preserving C-order cube adapter | synthetic non-square/mask tests |
| TeX L249–253: per-feature centering/scaling | default `fit_pca` uses axis 0 | algebraic PCA tests; differs from notebooks |
| Notebook Kyriale cells 13–16: row normalization, then raw projection | one consistent standardized fit/transform | intentional correction; compare real results |
| TeX L259: projection notation | components P,D, scores Z @ components.T | explicit inverse and shape contract |
| TeX L269–307: weighted GK updates and d² cost | regularized covariance, squared cost, stable normalized memberships | independent NumPy one-step reference |
| Unbatched covariance has no ridge; batched adds 1e-6 and forces float32 | one explicit positive ridge; float64 both backends | methodological extension; JAX parity pending |
| Fixed random key 69 and usually hard U | configurable seed and soft U, optional custom U | repeatability and dead-cluster tests |
| Paper m>=1, probability phrasing | require m>1; call outputs membership degrees | mathematical/domain constraints documented |
| Paper Kyriale P=5,K=7,m=2.3 | no claim of universally correct default | case-study reproduction blocked by missing data |
| Paper alternatives (t-SNE, Laplacian, ICA) | t-SNE/Laplacian public: fresh, tested implementations (this version); ICA remains a private reference | ICA audit-flagged buggy; t-SNE/Laplacian new code, not ports |
| Paper GPU acceleration | optional JAX implementation | no GPU test or speed claim in this draft |

Read the PDF/TeX methods directly; the TeX is available without lost equation extraction.
PDF methods and TeX were cross-checked at text level; figure-level reproduction was not
performed. Historical notebook outputs are not a validation oracle for corrected code.

Engineering references consulted on 2026-12-05:
- Python Packaging User Guide: https://packaging.python.org/en/latest/tutorials/packaging-projects/
- JAX installation guide: https://docs.jax.dev/en/latest/installation.html

Name search did not establish that xrf-fgk is available; the PyPI page could not be
retrieved reliably. Verify directly on PyPI and TestPyPI immediately before registration.
Alternative branding: “SpectraFuzz” is broader; “Pentimento XRF” evokes hidden painting
layers but is less descriptive. No availability or trademark clearance is claimed.
