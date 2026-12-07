# Ponytail audit — xrf-fgk prima di PyPI

**Cosa fa la repo:** analizza datacubi MA-XRF con PCA e fuzzy Gustafson–Kessel, restituisce mappe di membership ed esporta risultati NPZ/HDF5. Espone anche t-SNE e Laplacian Eigenmaps. Carico assunto: un ricercatore su ROI/mappe locali, anche con GPU da 16 GiB; nessun benchmark pesante eseguito.

**Verdetto: non pubblicherei ancora questa versione come stabile.** Quattro problemi riprodotti richiedono correzione; tre altri interventi sono consigliati. Il percorso PCA standard + GK supera i controlli eseguiti. Nessun file sorgente è stato modificato.

Snapshot: ZIP `xrf-fgk-main.zip`, versione dichiarata `0.1.0.dev0`, audit del 2026-12-06. I riferimenti sono relativi alla radice della repo e valgono per questo snapshot.

## Must fix

### 1. t-SNE può convergere su coordinate puramente casuali
`src/xrf_fgk/embeddings.py:56–76,153–180`

- **Cos'è:** costruzione delle probabilità di vicinanza usate dall'ottimizzazione.
- **Problema:** con `X = np.arange(6.)[:,None] * 1e9`, perplexity=2, tutte le probabilità diventano zero: la funzione restituisce `converged=True`, loss=0 dopo 2 iterazioni e coordinate identiche all'inizializzazione casuale. Anche con scala 1, quattro righe sommano a **0.5** anziché 1; con scala 1e-9, la perplexity effettiva è 5 anziché 2.
- **Fix minimo:** normalizzare gli esponenziali in modo stabile, escludendo la diagonale prima dello shift; usare limiti di ricerca adattivi e verificare somma per riga/perplexity raggiunta, gestendo esplicitamente le distanze a pari merito. Aggiungere i tre casi di scala come regressione: nessun risultato valido con P nulla o non normalizzata.
- **Se ignorato:** una mappa apparentemente valida può non contenere informazione sui dati, senza alcun errore per l'utente.

### 2. Gli export perdono la modalità di normalizzazione PCA
`src/xrf_fgk/io.py:20–33`; `src/xrf_fgk/pca.py:51–62`

- **Cos'è:** metadati che accompagnano risultati, componenti e parametri salvati.
- **Problema:** `normalize_channel` e `normalize_intensity` non vengono esportati; una run con `False/True` produce un NPZ senza entrambi i campi. Nel ramo per-spettro, inoltre, `pca_mean`/`pca_scale` salvati non descrivono da soli la trasformazione applicata.
- **Fix minimo:** salvare entrambi i flag nel JSON condiviso da NPZ/HDF5, documentare i campi dipendenti dalla modalità e testare il roundtrip delle combinazioni. Conservare anche `batch_size` nel risultato/metadati se si promette riproducibilità del percorso di calcolo.
- **Se ignorato:** chi riceve un file non può ricostruire in modo affidabile quale preprocessing abbia prodotto le mappe.

### 3. La PCA per-spettro espone un'“explained variance” che non è varianza tra campioni
`src/xrf_fgk/pca.py:91–115`

- **Cos'è:** statistiche che guidano la scelta del numero di componenti.
- **Problema:** `fit_pca(np.tile([1.,2.,3.], (4,1)), 2, normalize_channel=False)` restituisce prima varianza circa **4** e rapporto circa **100%**, mentre la varianza dei punteggi tra i quattro spettri identici è **0**. La SVD di dati non centrati per feature misura qui energia rispetto all'origine, non la varianza campionaria dichiarata.
- **Fix minimo:** se si mantiene la decomposizione legacy, chiamare queste quantità energia/frazione di energia e non presentarle come explained variance; in alternativa centrare le feature dopo il preprocessing, conservare il relativo offset e dichiarare il cambio di metodo. Non cambiare silenziosamente la convenzione scientifica.
- **Se ignorato:** la UI può mostrare “100% di varianza spiegata” in un campione privo di variabilità tra spettri.

### 4. Laplacian Eigenmaps accetta un grafo completamente privo di archi
`src/xrf_fgk/embeddings.py:224–233`

- **Cos'è:** le similarità tra campioni definiscono il grafo di cui si calcolano gli autovettori.
- **Problema:** `fit_laplacian(np.arange(6.)[:,None], bandwidth=.001)` azzera tutti i pesi per underflow; il clamp dei gradi nasconde il problema e restituisce autovalori `[1,1]` con coordinate della base canonica. Non esiste più una struttura di vicinanza da rappresentare.
- **Fix minimo:** rifiutare nodi isolati/pesi degeneri prima di normalizzare e verificare i casi disconnessi prima di scartare sempre un solo autovettore. Aggiungere il caso piccolo sopra e un grafo con più componenti connesse.
- **Se ignorato:** coordinate arbitrarie legate all'ordine delle righe possono apparire come una struttura dei dati.

## Should fix

### 5. L'obiettivo t-SNE non ha la normalizzazione annunciata
`src/xrf_fgk/embeddings.py:88–114,153–154`; `docs/validation.md`, sezione “M2 — embeddings”

- **Cos'è:** loss, gradiente, learning rate e tolleranza del t-SNE pubblico.
- **Problema:** su 12 punti regolari P somma a **12**, non 1: si usa la distribuzione condizionale per righe al posto di quella congiunta simmetrizzata. Il gradiente è 12 volte quello con `P_joint=(P+P.T)/(2*N)`; il test alle differenze finite verifica la coerenza interna della formula attuale, non la corrispondenza al contratto “standard t-SNE”.
- **Fix minimo:** dopo aver risolto #1, costruire P_joint e adattare learning rate/tolleranza e test di riferimento; oppure dichiarare esplicitamente la convenzione di obiettivo scalato e compensare i parametri. La normalizzazione standard è quella del paper originale, algoritmo 1.
- **Se ignorato:** cambiare N cambia implicitamente la scala del passo e della soglia di arresto. Con righe correttamente normalizzate non è, da solo, un cambio dei minimi: il problema è il contratto numerico e la dinamica di ottimizzazione, non un gradiente algebricamente sbagliato.

### 6. `final_loss` non appartiene alle coordinate restituite
`src/xrf_fgk/embeddings.py:163–187`

- **Cos'è:** diagnostica finale dell'embedding.
- **Problema:** si misura la loss, si aggiornano le coordinate, poi si restituisce la vecchia loss. Su un fixture 12x3, perplexity=6, max_iter=1: valore dichiarato **37.0925101156**, valore ricalcolato sulle coordinate restituite **37.0938846646**.
- **Fix minimo:** valutare la condizione d'arresto sullo stato coerente e ricalcolare la loss dopo l'ultimo aggiornamento, oppure arrestarsi prima di aggiornare lo stato già accettato. Testare `final_loss == loss(returned_coordinates)` e il percorso di convergenza.
- **Se ignorato:** il risultato dichiara una qualità diversa da quella effettiva; anche il flag di convergenza precede un ulteriore passo non verificato.

### 7. Il suggerimento di 10k–20k campioni sottostima la memoria degli embedding
`src/xrf_fgk/embeddings.py:16–22,104–114,163–165`; `README.md`, sezione embeddings

- **Cos'è:** protezione e consiglio per limitare il costo delle matrici dense.
- **Problema:** a N=20.000 non scatta alcun warning, ma una sola matrice N,N occupa **3.2 GB** e il tensore `diff` N,N,2 **6.4 GB**; altre matrici e intermedi sono contemporaneamente vivi. Con il default dichiarato di ~30% su GPU da 16 GiB, `diff` da solo supera già il budget; è una deduzione dalle allocazioni, non un OOM provocato durante l'audit.
- **Fix minimo:** basare guardia e raccomandazioni sugli intermedi effettivi e su un budget esplicito, non su una sola matrice. Nel gradiente usare prodotti matriciali per evitare N,N,d; riusare inoltre le distanze già restituite da `_conditional_q` invece di calcolarle due volte.
- **Se ignorato:** seguire il consiglio del README può esaurire la memoria anche senza raggiungere la soglia d'allarme.

## Evidenza e copertura

- Suite eseguita: **40 test scoperti, 37 passati, 3 saltati**; JAX e h5py non disponibili qui. Comando dalla radice: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v`.
- Riproduzioni aggiuntive: `reproduce_audit.py`, con sole dipendenze NumPy e package sotto audit. Il caso #2 è stato eseguito via NPZ; HDF5 usa lo stesso costruttore dei metadati ma non è stato eseguito.
- Letti tutti i moduli runtime, i test, packaging, CI, Docker, esempi Python e documentazione pertinente. Nessun problema nuovo emerso dai test del percorso standard PCA+GK; ciò non equivale a prova di assenza di bug.
- Il repository riporta build, GPU e dati reali verificati dall'altro agente. Sono evidenze dichiarate nello snapshot, non risultati rieseguiti qui.
- Build/twine/hatchling assenti: tentata installazione in venv separato, fallita perché l'indice dell'ambiente non fornisce `build`. Nessuna build nuova, nessun clean-wheel test nuovo e nessun upload effettuato.
- L'audit precedente riguarda il codice legacy: i finding qui sono sul package corrente, inclusi i nuovi embedding; non ho riproposto come aperti i bug legacy già risolti.

## Percorso minimo verso il rilascio

1. Correggere #1–4, oppure togliere temporaneamente dalla superficie pubblica i percorsi non ancora corretti; risolvere #2 anche per una release limitata a PCA standard+GK.
2. Aggiungere regressioni che falliscono prima della correzione; sistemare #5–7 se gli embedding restano inclusi.
3. Allineare AGENTS/plan/scientific_notes allo stato attuale: descrivono ancora gli embedding come esclusi e alcuni backend come non verificati, contrariamente a README e timeline. Non riaprire automaticamente lavoro già documentato.
4. Sul commit corretto ripetere CPU/JAX/HDF5, build e installazione del wheel in ambiente pulito; preparare una rc. Aggiornare versione/classifier/README per la release effettiva, senza pubblicare per errore `0.1.0.dev0` come stabile.

**Lean:** nessun framework nuovo. La correzione #7 elimina un calcolo N,N ripetuto e il tensore N,N,d; #2 richiede pochi campi, non un nuovo formato. Le stime prestazionali oltre ~10M pixel vanno trattate come ipotesi, non soglie universali dedotte da un unico benchmark a 222k pixel.

**Non verificato:** JAX CPU/GPU, HDF5 runtime, memoria/tempi su mappe grandi, dati reali, notebook end-to-end, installazione wheel/sdist, Docker, stato della CI remota e disponibilità del nome su PyPI. Per questi controlli finali servono l'ambiente dell'agente e gli artefatti/log del commit corretto; non servono per riprodurre i bug elencati.

Riferimenti primari per il contratto t-SNE e le impostazioni GPU:
- van der Maaten & Hinton, 2008, algoritmo 1 e appendice A: https://jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf
- JAX GPU memory allocation: https://docs.jax.dev/en/latest/gpu_memory_allocation.html
