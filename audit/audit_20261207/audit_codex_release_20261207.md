# Ponytail audit di rilascio — 7 dicembre 2026

**Cosa fa la repo:** PCA e fuzzy Gustafson–Kessel su datacubi MA-XRF, con mappe spaziali, export e due embedding pubblici. Carico assunto: uso scientifico interattivo su ROI, con controllo delle risorse prima delle mappe grandi.

**Verdetto: NO alla pubblicazione di questo snapshot come 0.1.0 stabile.** Due problemi gravi riprodotti negli embedding restano bloccanti. La base PCA standard + GK supera i controlli eseguiti: non serve riaprire l'intero progetto. Una build di sviluppo su TestPyPI resta possibile come collaudo di distribuzione, non come attestazione di correttezza scientifica.

Snapshot: `xrf-fgk-main(1).zip`. Versione effettiva: `0.1.0.dev0`; classifier ancora Pre-Alpha. Nessuna modifica ai sorgenti, nessun upload. Hash del file in `source_snapshot.json`.

## Must fix

### 1. P1 — t-SNE può dichiarare convergenza durante il riscaldamento
**File:** `src/xrf_fgk/embeddings.py:204–233`.

- **Cos'è:** le prime 50 iterazioni amplificano le attrazioni (*early exaggeration*); dopo viene ottimizzato il normale embedding.
- **Problema:** il controllo di arresto è già attivo al secondo passo. Su 200 punti in due gruppi ben separati, seed dati 11, perplexity 20 e parametri predefiniti, restituisce `n_iter=2`, `converged=True`, loss iniziale **2.2050926876** e finale **2.2051133516**: non ha nemmeno completato la fase iniziale.
- **Fix minimo:** disabilitare l'arresto durante l'early exaggeration, azzerare lo storico di confronto al cambio di fase e verificare la convergenza sullo stato effettivamente restituito nella fase ordinaria. Aggiungere questo caso al test; non limitarsi ad abbassare globalmente `tol`.
- **Se ignorato:** l'app presenta come convergente una mappa quasi iniziale con loss persino peggiorata. Come verifica diagnostica, stesso input/seed con `tol=1e-15` e 1000 iterazioni arriva a **0.2416755001**, senza cambiare algoritmo o dati.

### 2. P1 — Laplacian scarta una direzione informativa di un grafo connesso
**File:** `src/xrf_fgk/embeddings.py:292–302` (conteggio `eigenvalues < 1e-10`).

- **Cos'è:** il codice conta le direzioni banali da escludere prima di scegliere le coordinate.
- **Problema:** assume che ogni autovalore sotto 1e-10 rappresenti un componente disconnesso. Nel fixture di 20 punti dello script, **tutti i pesi fuori diagonale sono positivi**, dunque il grafo è connesso: gli autovalori iniziali sono circa `0, 4.73e-11, 1.1108194`; il codice scarta anche la seconda direzione e restituisce quella da **1.1108194**.
- **Fix minimo:** determinare i componenti connessi dal grafo effettivo, non da una soglia assoluta sugli autovalori; se il grafo è connesso, scartare solo il modo banale. Un'eventuale soglia per trattare pesi deboli come archi assenti deve essere una scelta esplicita, coerente con il grafo usato nella decomposizione.
- **Se ignorato:** si elimina proprio la separazione tra gruppi debolmente collegati. Nel fixture il divario tra le medie dei gruppi passa da **0.4472** nella direzione corretta a **6.62e-6** in quella restituita.

## Should fix prima di dichiarare chiuso il precedente audit

### 3. P2 — La stabilizzazione delle affinità gaussiane è ancora incompleta
**File:** `src/xrf_fgk/embeddings.py:69–96`.

- **Cos'è:** normalizzazione delle probabilità e ricerca della perplexity di t-SNE.
- **Problema:** la diagonale zero resta dentro il massimo di `a=-d2/(2*sigma²)`, quindi `m=a.max(...)` vale zero e lo shift non protegge gli esponenziali dei vicini. Il vecchio caso `X=np.arange(6.)[:,None]`, perplexity=2, ora solleva `FloatingPointError`, mentre moltiplicare lo stesso input per 1e-9 o 1e9 lo fa accettare.
- **Fix minimo:** escludere la diagonale **prima** di trovare il massimo, mantenere la normalizzazione stabile e controllare somma per riga e target; gestire esplicitamente le perplexity al limite imposto dai vicini a pari distanza. La regressione deve riusare i sei punti del vecchio audit, non soltanto un altro dataset gaussiano scalato.
- **Se ignorato:** un semplice cambio di unità decide se il medesimo problema viene accettato. Il nuovo controllo finale è un miglioramento: questo caso ora fallisce esplicitamente, anziché dichiarare un falso risultato valido come nella versione precedente.

## Stato delle sette segnalazioni precedenti

| Finding precedente | Esito su questo snapshot |
| --- | --- |
| Affinità t-SNE non valide | Parzialmente risolto: controlli aggiunti; rimane #3 e la nuova convergenza prematura #1. |
| Export senza flag PCA | Risolto: normalize_channel, normalize_intensity e batch_size presenti; test NPZ passa. HDF5 non rieseguito qui. |
| Varianza della modalità per-spettro | Semantica chiarita come energia in codice/docs; i nomi storici dei campi restano. Non lo tratto come nuovo blocco purché chi visualizza rispetti la convenzione documentata. |
| Grafo vuoto/nodi isolati | Rifiutati e coperti da test; il nuovo conteggio dei componenti introduce #2. |
| Obiettivo t-SNE non normalizzato | Risolto per la fase ordinaria: P congiunta simmetrizzata, somma 1 e test del gradiente. |
| final_loss riferita a coordinate vecchie | Risolto per il valore restituito; il flag di convergenza ha il problema #1. |
| Memoria degli embedding | Migliorato: eliminato N,N,d, riusate le distanze e warning a 20k. La stima di tre matrici resta orientativa, non un limite garantito di picco. Nessun test OOM eseguito. |

## Verifiche reali e limiti

- **49 test scoperti: 46 passati, 3 saltati.** JAX e h5py non disponibili nell'ambiente dell'audit. Comando dalla radice: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v`.
- Analizzato il diff completo dei sorgenti rispetto allo ZIP precedente, i nuovi test, i metadati di distribuzione e le parti pertinenti di README/docs/CI. Riprodotti separatamente i casi sopra, solo NumPy, con input piccoli.
- La suite verde non verifica i nuovi casi #1–2. I test su Laplacian controllano un grafo realmente disconnesso, non un grafo connesso con un autovalore piccolo ma informativo.
- `build`, `hatchling`, `twine`, JAX e h5py sono assenti: nessuna nuova attestazione di build, clean install, GPU o HDF5. I precedenti log dell'altro agente non costituiscono una build del prossimo commit corretto.
- Non rieseguiti dati reali, notebook completo, CI remota, benchmark grandi o installazione da indice. Non è stato verificato nuovamente il nome PyPI. Per questi controlli finali usare l'ambiente di rilascio; non sono necessari altri dati per correggere i finding riprodotti.

## Via più corta al rilascio

1. Correggere #1 e #2 con le regressioni allegate; completare #3 se t-SNE resta parte della release pubblica. Nessun nuovo framework o riscrittura del core.
2. In alternativa, rimandare gli embedding: escluderli realmente dall'API pubblica e dalle funzionalità promesse, conservando PCA+GK. Scrivere soltanto “experimental” non corregge un `converged=True` falso.
3. Sul commit definitivo eseguire suite CPU/JAX/HDF5, build wheel/sdist, controllo metadati e test del wheel in ambiente pulito. Preparare una rc e collaudarla su TestPyPI prima della stabile.
4. Per 0.1.0 aggiornare versione unica, README/CITATION/changelog e classifier. Lo ZIP attuale produce ancora **0.1.0.dev0**, non 0.1.0.

**Verdict:** no-go alla stabile con gli embedding nello stato attuale; possibile proseguire con una build di sviluppo esplicitamente non stabile per il collaudo su TestPyPI. Nessuna pubblicazione è stata eseguita.
