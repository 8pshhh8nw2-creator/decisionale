# Sport Club Decision Lab

**Dalla previsione delle presenze al palinsesto da pubblicare.** Un progetto portfolio end-to-end che aiuta il responsabile di un centro sportivo a decidere ogni settimana quali lezioni mantenere, spostare, aggiungere o rimuovere.

> **Dati sintetici.** Il centro, i prezzi, i costi e le presenze sono simulati. I risultati mostrano il metodo, non un beneficio ottenuto da un cliente reale.

## Abstract (English)

Sport Club Decision Lab is an end-to-end decision-support project for a fictional sports club in Bologna, Italy. Every Thursday, an operations manager must publish next week's timetable for two rooms, five course types and eight instructors, within a weekly budget. The project generates 18 months of synthetic lesson data, forecasts attendance with point-in-time features, and compares a historical baseline with a gradient boosting model using expanding-window validation and a separate test period. A mixed-integer optimiser then selects the timetable that maximises estimated contribution margin, subject to budget, room, instructor, qualification and course-coverage constraints. When no feasible plan exists, it explains the conflict instead of relaxing a constraint. Each recommendation includes a reason, its incremental cost and its value, and is stress-tested under three demand scenarios. Because the data are synthetic, the project can also audit itself: it shows how much of the estimated gain survives in the simulated world. Built with Python, scikit-learn, SciPy, Streamlit and Plotly.

## Avvio rapido

Serve Python 3.11 o successivo.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_data        # 1. genera i dati
python -m src.train_model          # 2. valida, sceglie il metodo, prevede
python -m src.pitch                # 3. aggiorna pitch e tabelle dei risultati
python -m pytest                   # 4. esegue i test
streamlit run app.py               # 5. avvia dashboard e presentazione
```

Dati e risultati sono già nel repository: per vedere subito l'app bastano installazione e passo 5. Esegui i comandi dalla cartella del progetto.

## Risultati

Questa sezione è scritta da `python -m src.pitch`.

<!-- results:start -->
| Previsione (MAE, persone per lezione) | Baseline | Modello ML |
|---|---:|---:|
| Validazione a finestre espandenti (974 lezioni) | 2,92 | 2,75 |
| Test finale (294 lezioni) | 2,99 | 2,69 |

Metodo usato nel simulatore: **modello ML**.

| Piano settimanale, scenario centrale | Attuale | Proposto |
|---|---:|---:|
| Lezioni | 32 | 33 |
| Spesa variabile | 1.418 € | 1.470 € |
| Presenze stimate | 327 | 382 |
| Tasso di occupazione | 56% | 65% |
| Margine di contribuzione stimato | 977 € | 1.366 € |
| Margine nello scenario prudente | 183 € | 533 € |
| Margine ricalcolato nel mondo simulato | 1.028 € | 1.201 € |

Il guadagno stimato è +389 € a settimana; nel mondo simulato è +173 €. La differenza è l'ottimismo tipico di chi sceglie le opzioni con la stima più alta, più l'avvio lento delle lezioni nuove. Tutti i valori sono simulati.
<!-- results:end -->

I numeri qui sopra usano Python 3.13, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0 e SciPy 1.18.1. Con altre versioni i dati restano identici, ma le previsioni del modello possono spostare i margini di qualche punto percentuale: riesegui i passi 1-4 per riallineare testi e tabelle.

## Che cosa fa l'app

| Schermata | A che cosa serve |
|---|---|
| **Executive Overview** | La decisione della settimana e i KPI del piano attuale |
| **What-if Simulator** | Budget, assenze, corsi obbligatori, lezioni da mantenere; «Ricalcola il piano» |
| **Schedule Comparison** | Calendario prima e dopo, motivo e valore di ogni modifica, compromessi |
| **Model & Evidence** | Baseline contro ML, scenari, domanda nascosta, verifica del piano, limiti |
| **Presentazione** | Sei schermate con demo dal vivo e note del relatore |

![Confronto delle alternative nella presentazione](docs/img/confronto_alternative.png)

![Palinsesto proposto con le modifiche evidenziate](docs/img/palinsesto_proposto.png)

Casi pronti: istruttore assente il martedì sera, corso poco redditizio mantenuto per continuità, corso obbligatorio senza istruttori (nessun piano possibile).

## Come funziona

```
generate_data ──> features ──> train_model ──> optimizer ──> decision ──> app
 dati sintetici   solo passato  baseline o ML   vincoli       motivi e    dashboard e
                                + 3 scenari     e obiettivo   alternative presentazione
                                                     └── kpis: stesse definizioni per ogni piano
```

- **Previsione.** Target: presenze per lezione. Le variabili usano solo lezioni precedenti al giorno della decisione. Il modello ML entra nel simulatore solo se batte la baseline in validazione e nel test.
- **Scenari.** Prudente e favorevole sommano alla stima il 20° e l'80° percentile degli errori fuori campione. Non sono intervalli di confidenza.
- **Ottimizzazione.** `scipy.optimize.milp`, una variabile binaria per ciascuna delle 286 lezioni candidate. Un test confronta la soluzione con l'enumerazione completa su un caso piccolo.
- **Valore di ogni modifica.** Il problema viene risolto di nuovo rifiutando solo quella modifica.

## Struttura

```
app.py                         interfaccia Streamlit
src/config.py                  ipotesi del caso
src/generate_data.py           dati sintetici
src/features.py                variabili note alla data della decisione
src/train_model.py             validazione, scelta del metodo, previsioni
src/kpis.py                    KPI e differenze tra piani
src/optimizer.py               MILP, controllo dei vincoli, diagnosi dei conflitti
src/decision.py                motivi, alternative, casi pronti
src/pitch.py                   testi con numeri calcolati
src/charts.py                  grafici, calendario, tabella delle modifiche
tests/                         test su variabili, ottimizzatore, KPI e app
data/, artifacts/              dati generati e risultati
docs/caso_aziendale.md         decisione, vincoli, scelte di modellazione
docs/data_dictionary.md        dizionario dei dati
docs/business_model_canvas.md  Canvas e progetto pilota
docs/pitch_3_minuti.md         script con battute e clic
docs/guida_colloquio.md        spiegazione dei moduli e domande da colloquio
```

## Limiti

- **Previsione, non causalità.** Il modello non prova che spostare una lezione sposti gli iscritti.
- **Stime ottimiste sul piano scelto.** L'ottimizzatore preferisce le lezioni con la stima più alta: il guadagno stimato va ridimensionato, come mostrano i risultati.
- **Lezioni indipendenti.** Non è stimata la concorrenza tra lezioni simili.
- **Una settimana alla volta.** Contratti, riposi e preferenze degli istruttori non sono modellati.
- **Margine di contribuzione, non utile netto.** I costi fissi sono esclusi.
- **Abbonamenti semplificati.** Il simulatore può togliere il ricavo alle presenze in abbonamento, ma non misura quanto vale trattenere un iscritto.
