# CLAUDE.md — market-valuation

Webapp Streamlit + CLI per la valutazione di titoli azionari: fair value (DCF con
simulazione Monte Carlo dei ricavi) e backtest di strategie tecniche (RSI, MFI,
distribuzione dei rendimenti, onde di Elliott). Dati da Yahoo Finance
(`yahooquery`) e Damodaran (`market_info/*.xlsx`), risultati salvati su
PostgreSQL via SQLAlchemy.

## Comandi

| Scopo | Comando |
|---|---|
| Ambiente | `uv sync` (Python 3.14, gestito da `uv`) |
| Webapp | `make webapp` |
| Lint + format | `make lint` |
| Test (senza rete) | `uv run pytest` |
| Test di integrazione (Yahoo reale) | `uv run pytest -m integration` |
| Security check dipendenze | `make security-check` |
| Migrazione DB | `uv run alembic revision --autogenerate -m "..."` poi `uv run alembic upgrade head` |

I segreti (DB, login) sono in `.streamlit/secrets.toml` (o nei secrets di
Streamlit Cloud), letti in modo lazy da `config.get_config()`. Importare il
pacchetto non legge segreti, non crea l'engine e non tocca il DB: l'engine nasce
al primo `get_db()` (`db/database.get_engine`, sostituibile con `set_engine`
nei test) da `MV_DATABASE_URL`, dai secrets `[db]` o, se mancano entrambi, da
un SQLite locale `local_market_valuation.db` nella cartella di lavoro, creato
con `create_all`. I test non devono creare quel file: usare `set_engine` o
`MV_DATABASE_URL` verso un DB temporaneo. Le tabelle non si creano più all'import: le migrazioni Alembic
modificano uno schema esistente (la catena non crea le tabelle ed è solo
PostgreSQL), quindi per un DB nuovo si usa `db.main.init_db()` seguito da
`uv run alembic stamp head`. Alembic legge l'URL da `MV_DATABASE_URL` o, in
mancanza, da `get_config()`: mai scriverlo in `alembic.ini`.

## Struttura

- `single_name/backtest_engine.py` — kernel numerici puri numpy (RSI, MFI,
  z-score, simulazione trade). Nessuna dipendenza da pandas/streamlit/DB.
- `single_name/analysis_functions.py` — analisi fondamentale (WACC, cashflow) e
  wrapper pandas dei kernel, griglie di backtest.
- `single_name/backtesting_strategy.py` — orchestrazione `BackTesting` (scarica
  dati, lancia strategie, salva tramite il `Gateway` ricevuto).
- `single_name/utils.py`, `single_name/elliot_waves.py` — risultati come
  dataclass (`IndicatorPerformance`, `RetDistributionPerformance`,
  `ElliottWavePerformance`).
- `progress.py` — tipi `ProgressCallback`/`MessageCallback` e `progress_updater`
  (tqdm + callback), senza dipendenze dalla UI.
- `cmd_cli.py` — livello di servizio usato da pagine, CLI e batch; accetta
  `progress_callback`/`message_callback` (default: tqdm e `print`).
- `chart.py` — costruzione delle figure (plotly/matplotlib), senza Streamlit.
- `auth/authorization.py` — logica di login (`authenticate_user` → `LoginResult`),
  la gestione della sessione è in `pages/0_login.py`.
- `info_provider/` — adapter Yahoo/Damodaran. `db/` — modelli, schemi, CRUD,
  gateway. `pages/` — pagine Streamlit. `cli.py`, `cmd_cli.py`,
  `batch_backtest.py` — entrypoint.

## Regole di ingaggio (obbligatorie)

### 1. Suffisso del tipo nei nomi delle variabili
Le variabili che contengono strutture dati devono terminare con il tipo:

| Tipo | Suffisso | Esempio |
|---|---|---|
| `pandas.DataFrame` | `_df` | `prices_df` |
| `pandas.Series` | `_series` | `close_series` |
| `numpy.ndarray` | `_array` | `high_array` |
| `list` | `_list` | `trade_list` |
| `dict` | `_dict` | `simulation_element_dict` |
| `tuple` | `_tuple` | `params_tuple` |
| `set` | `_set` | `ticker_set` |
| oggetto ORM / classe di dominio | `_obj` | `company_obj` |

Gli scalari (`int`, `float`, `str`, `bool`, `date`) non richiedono suffisso. Si
applica a tutto il codice nuovo o modificato; il codice esistente si adegua
quando lo si tocca.

### 2. I test li esegue un sub-agent
L'agente che scrive o modifica il codice **non** scrive né esegue i test di quel
codice. A fine implementazione avvia un sub-agent (tool `Agent`) dandogli:
file modificati, comportamento atteso, convenzioni teoriche coinvolte (vedi
sotto) e casi limite noti — non le proprie conclusioni. Il sub-agent scrive i
test, li esegue e riporta esito e output. L'agente principale corregge il codice
e, se serve, rilancia un sub-agent per la verifica. Riportare all'utente l'esito
reale (anche i fallimenti).

### 3. Ogni nuova dipendenza passa il security check
Per aggiungere una libreria:
1. `uv add <pacchetto>==<versione>` (versione esplicita);
2. `make security-check` (pip-audit + pysentry; usa `../scripts/*_summary.py`);
3. se emergono vulnerabilità la dipendenza non si aggiunge: scegliere un'altra
   versione o alternativa e riferire all'utente.
Prima di aggiungere una libreria verificare che non basti numpy/pandas/scipy già
presenti. Rimuovere le dipendenze non più usate.

## Convenzioni finanziarie (non cambiarle senza chiedere)

- Segnale osservato alla chiusura di t-1, eseguito il giorno t.
- Ingresso al `high`, uscita al `low` (esecuzione conservativa); buy & hold dal
  primo `high` all'ultimo `low`.
- Posizione aperta a fine serie valutata all'ultimo `low` (mark-to-market).
- Strategie long-only, una posizione alla volta; segnali buy e sell nello stesso
  giorno ⇒ nessuna operazione.
- RSI di Wilder su variazioni close-to-close; MFI con flussi neutri esclusi.
- Rendimenti: `C_t / C_{t-w} - 1`; 252 sedute/anno; `Frequency` = periodi/anno.
- Costi: 0,1% del controvalore per ogni operazione (`TRANSACTION_COST_RATE`); una
  posizione aperta e il buy & hold pagano solo l'ingresso.
- Parametri scelti sul primo 70% dello storico (`TRAIN_FRACTION`), misurati fuori
  campione sul restante 30% partendo flat (colonne `*OOS*`). L'aggiornamento dei
  segnali riusa parametri e `oosStartDate` salvati.
- Nessun look-ahead: statistiche e indicatori usano solo dati fino a t-1 per
  decidere su t.
Se una formula diverge dalla teoria standard, segnalarlo e correggerlo
documentando la scelta nel docstring.

## Linee guida di codice

- **Prestazioni:** niente cicli Python su righe di DataFrame (`iterrows`,
  `.loc` in loop), niente `pd.concat` dentro un ciclo, niente `apply` per
  conversioni vettorizzabili. Calcoli pesanti in `backtest_engine.py` su array
  numpy. Se si tocca codice critico, misurare prima/dopo.
- **Separazione:** il codice di calcolo non importa `streamlit` né accede al DB;
  l'avanzamento e i messaggi si comunicano con le callback di `progress.py`, il
  salvataggio passa dal `Gateway` (`db/gateway.py`). Streamlit solo in `pages/`
  (helper di visualizzazione in `pages/utils.py`) e `app.py`; unica eccezione
  `config.get_config()`, che legge `st.secrets` al primo uso. Nessun effetto
  collaterale all'import (connessioni, `create_all`, lettura di segreti).
- **DB:** usare `db/crud.py`: `get_table(..., filter_dict={colonna: valore})`
  (lista ⇒ `IN`, `None` ⇒ `IS NULL`), `get_latest(...)` per l'ultima analisi
  per gruppo, `create_table`/`create_record`, `delete_record` (filtro
  obbligatorio). Mai `eval`, mai caricare intere tabelle per filtrare in pandas. Schema modificato solo
  con migrazioni Alembic.
- **Rete:** ogni chiamata a Yahoo passa dalle funzioni `_fetch_*` /
  `_ticker_obj` / `_search_quotes` di `info_provider/get_info_yahoo.py`,
  memorizzate con `ttl_cache` (`info_provider/cache.py`); mai chiamare
  `yahooquery` direttamente altrove. Il codice è sincrono: niente `async`. I test unitari non usano la rete (dati sintetici o fixture);
  quelli che la usano vanno marcati come integration.
- **Tipi e risultati:** type hint su funzioni pubbliche; per risultati con molti
  campi usare `@dataclass` invece di tuple lunghe.
- **Stile:** `make lint` prima di consegnare. Identificatori in inglese; testi
  mostrati all'utente in italiano (vedi `config.py`).

## Git e sicurezza

- Non lavorare su `main`; commit e push solo su richiesta esplicita.
- Mai committare `secrets.toml`, file `*.db`, `output/`, `temp/`, `.DS_Store`.
- Mai stampare o loggare credenziali (`Config`).

## Note di stato

- Dal refactor dei kernel di backtest (dicembre 2026) i risultati delle
  strategie RSI/MFI/RET/Elliott non sono confrontabili con quelli salvati prima.
- Onde di Elliott (dicembre 2026), modello nel docstring di
  `elliot_waves.py`: pivot alternati costruiti in tempo reale (estremo valido
  alla conferma, `m + window`), regole di Elliott (onda 2 sopra P0, onda 3
  oltre P1, onda 4 senza sovrapposizione, onda 5 oltre P3, onda 3 mai la più
  corta), buy a fine onda 2 e 4 filtrati dalla probabilità di raggiungere il
  target dell'onda 3/5 (orizzonte = durata dell'onda 1), sell a fine onda 5 e
  uscita quando il conteggio della posizione aperta si invalida (chiusura
  sotto P0/P1 o conteggio che non prosegue al minimo successivo). Eccezione
  voluta: a parità di giorno il sell ha la precedenza. Soglie onde 3/5 eliminate (`percEndOfTargetWave3/5`
  salvate come NULL). Griglia vettorizzata senza `multiprocessing.Pool`. I
  risultati EW salvati prima non sono confrontabili.
- Yahoo (dicembre 2026) non restituisce più `TotalRevenue` e spesso
  `DepreciationIncomeStatement` nel conto economico: l'adapter li riempie da
  `OperatingRevenue` e dalle voci D&A equivalenti
  (`INCOME_STATEMENT_FALLBACK_DICT` in `get_info_yahoo.py`). Senza questi dati
  ricavi e ammortamenti erano 0 e i fair value negativi.
- `cli.py` è il comando `company` (solo parsing e stampa); `cmd_cli.py` è il
  livello di servizio condiviso da pagine, CLI e batch.
- Debito tecnico aperto: i dizionari salvati dalle strategie (`dict_strategy`)
  potrebbero diventare dataclass con `to_record_dict()`.
- Dalla correzione del DCF (dicembre 2026) anche i fair value (`StocksSimulationEV`,
  `DataSimulationEV`) non sono confrontabili con quelli salvati prima. Scelte di
  modello documentate nei docstring: TV = NOPAT_n / WACC (RONIC = WACC), sigma dei
  ricavi = volatilità annua del prezzo, euristica P/E con benchmark 20.
