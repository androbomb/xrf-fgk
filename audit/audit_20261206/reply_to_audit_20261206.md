# Risposta all'audit del 2026-12-06 — xrf-fgk

**Snapshot auditato:** ZIP `xrf-fgk-main.zip` (sha256 `adb62ab864c75dab109cece03b39e23eb2eb5a271d5054fd79c373353e9bece3`), versione dichiarata `0.1.0.dev0`, audit del 2026-12-06.
**Verifiche qui eseguite (2026-12-07):** 49 test passano (~18 s, `JAX_ENABLE_X64=1`), CI verde su entrambi i commit. Fix: `6cdc8ff` (correzioni + test) + `f64d9e2` (to_do aggiornato).

## Must fix

### 1. t-SNE può convergere su coordinate puramente casuali — **RISOLTO**
Ricerca adattiva per riga: bracket iniziale `[1e-5, 1e5]`, espansione fuori bordo quando il target di entropia è irraggiungibile, e verifica finale — se l'entropia non raggiunge il target raise `FloatingPointError`. Regressioni: scala 1e-9 e 1e9, righe identiche (P nulla → errore esplicito, mai converged su P non normalizzata). I per-row conditionals sono verificati (somma 1 per riga) in `test_tsne_objective_normalized`.

### 2. Gli export perdono la modalità di normalizzazione PCA — **RISOLTO**
`metadata_json` (NPZ e HDF5) ora registra `normalize_channel`, `normalize_intensity` e `batch_size` (da `GKResult.batch_size`; `None` per full-batch). `pca_mean`/`pca_scale` documentati come descrittori channel-wise: con il ramo legacy per-spectrum non ricostruiscono la trasformazione applicata — documentato in `docs/api.md`. Roundtrip test: `test_metadata_roundtrip_records_pca_flags_and_batch_size`.

### 3. PCA per-spettro — "explained variance" che non è varianza — **RISOLTO (solo etichettatura, nessuna modifica al metodo)**
Confermato come preferire nessuna modifica della convenzione scientifica: `fit_pca` non cambia. Le quantità sono ora esplicitamente etichettate come energia vs origine (`s^2/(N-1)`, rapporto = frazione di energia totale), non varianza campionaria delle score — con il ramo legacy per-spectrum è energia SVD non centrata (le righe sono forzate a media zero). Documentato in `pca.py`, `docs/api.md` e nel campo `PCAResult`.

### 4. Laplacian accetta un grafo privo di archi — **RISOLTO**
Graphs with no edges (all-zero heat-kernel weights), isolated nodes, zero-distance degenerate inputs e graph with too few non-trivial directions: tutti `ValueError` esplictiti. Le direzioni costanti per componente connessa vengono rimosse tutte (prima solo la prima): test `test_laplacian_disconnected_graph` verifica autovalori non nulli e coordinate finite su due cluster disconnessi.

## Should fix

### 5. L'obiettivo t-SNE non ha la normalizzazione annunciata — **RISOLTO**
`P_joint = (P + P.T) / (2N)` (somma 1, diagonale zero) — la convenzione del paper, algoritmo 1 / appendice A. `Q` = Student-t congiunto normalizzato. Gradiente `4*(Y * A.sum(axis=1)[:,None] - A @ Y)` verificato per finite differences (test esplicito); stesso P usato per obiettivo e gradiente. Early exaggeration (P x 4 per le prime 50 iterazioni) e momentum (0.5 < iter 250, 0.8 poi) dal paper; default `learning_rate=50.0` (prima 10.0, tarato sul codice rotto). Test: `test_tsne_objective_normalized`, parità numpy↔JAX (atol 1e-6).

### 6. `final_loss` non appartiene alle coordinate restituite — **RISOLTO**
`final_loss` è ricalcolato sulle coordinate restituite (plain KL, non exaggerated); `initial_loss` è il plain KL all'inizio. `TsneResult` docstring: l'`n_iter` è il numero reale di iterazioni completate. Test: `test_tsne_final_loss_matches_returned_coordinates`.

### 7. Il suggerimento di 10k–20k campioni sottostima la memoria — **RISOLTO**
Warning budget basato sulle tre dense matrici N x N (~24 byte per coppia; warn sopra ~8 GB → ~18k punti; N = ~32k era troppo pessimista). Gradiente con `A @ Y` (nessuna (N,N,d) broadcast) e reimpiego della matrice di distanze già calcolata. README aggiornato. Test: `test_warn_if_large_budget_logic` (helper diretti, senza allocare 9.6 GB).

## Percorso minimo verso il rilascio — stato

1. Finding #1–4 corretti + test di regressione (commit `6cdc8ff`). #2 corretto per i percorsi PCA standard + GK. Percorsi legacy (per-spectrum PCA): etichettati, non nascosti.
2. Regressioni mancanti aggiunte; #5–7 risolti (embedding restano in superficie pubblica).
3. Docs allineate: `README.md`, `docs/api.md`, `CHANGELOG.md`, `to_do.md`. AGENTS.md/plan/scientific_notes: audit non li menzionava come incoerenti — non resi incoerenti da queste correzioni (nessun percorso disabilitato).
4. **Non ancora fatto:** wheel/sdist rebuild + fresh-venv install + full re-run (CPU/JAX/HDF5) sul commit corretto, rc artifacts, e CI remota verifica finale. **Versioni:** `0.1.0.dev0` invariata — non pubblicare come stabile. **Publish:** NON autorizzato — richiede autorizzazione esplicita dell'utente.

## Note

- Audit materials spostati sotto `audit/audit_20261206/` (README, audit, `reproduce_audit.py`, snapshot, ZIP). I file restano fuori dal repo (`.gitignore`).
- `__scratch_fd.py` (scratch di investigazione) rimosso dal worktree prima del commit.
- Il calcolo `final_loss`/`initial_loss` è il plain KL (non exaggerated): correttezza rispetto al contratto "standard t-SNE".
- Audit re-verification (esterno) e scadenza CI remota: attesi; non rivendicati qui.
