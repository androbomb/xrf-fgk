# Audit riproducibile, senza modifiche alla repo

Leggi `audit_codex_pypi.md`. I finding si riferiscono allo snapshot ZIP fornito,
non al vecchio starter. Lo script stampa i controesempi: non è una suite che deve
passare né modifica i sorgenti. Scrive un NPZ temporaneo eliminato automaticamente.

Con il package corretto le osservazioni devono cambiare come indicato nel report.
Dalla radice della repo, usando il percorso effettivo allo script:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python /path/to/reproduce_audit.py
```

Per l'agente: correggi prima i finding 1–4; aggiungi i relativi test di regressione.
Se gli embedding restano pubblici, risolvi anche 5–7. Non cambiare silenziosamente
il metodo della modalità legacy. Ripeti i controlli sul wheel costruito dal commit
corretto. Non pubblicare su TestPyPI/PyPI senza autorizzazione esplicita.
