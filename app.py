"""Sport Club Decision Lab: Streamlit dashboard and interactive presentation.

Run:  streamlit run app.py

The app only displays and triggers: forecasts come from src.train_model, plans from
src.optimizer, KPIs from src.kpis. Dashboard and presentation share the same state.
"""
from __future__ import annotations

import re
from dataclasses import replace

import pandas as pd
import streamlit as st

from src import charts
from src import config as cfg
from src.decision import (CHANGE_LABELS, HIGH_SOLD_OUT_RATE, alternatives, continuity_preset, decide, euro, infeasible_preset,
                          load_decision_data, number, robustness, simulated_world_audit,
                          tuesday_evening_preset)
from src.features import DEPTH_LABELS
from src.kpis import add_economics
from src.optimizer import PlanConfig
from src.pitch import demo_facts, gap, pitch_steps

st.set_page_config(page_title="Sport Club Decision Lab", page_icon="🗓️", layout="wide")

PAGES = ["Executive Overview", "What-if Simulator", "Schedule Comparison", "Model & Evidence"]
PRESENTATION = "Presentazione"
WIDE = {"width": "stretch"}
SPLIT_LABELS = {"fold_1": "Finestra 1", "fold_2": "Finestra 2", "fold_3": "Finestra 3",
                "fold_4": "Finestra 4", "test": "Test finale"}


# --- Data and cached computations -------------------------------------------
@st.cache_data
def get_data():
    return load_decision_data()


@st.cache_data
def get_evidence():
    history = pd.read_csv(cfg.DATA_DIR / "lesson_history.csv")
    latent = pd.read_csv(cfg.SIMULATION_DIR / "latent_demand.csv")
    predictions = pd.read_csv(cfg.ARTIFACTS_DIR / "oof_predictions.csv", parse_dates=["week_start"])
    return history, latent, predictions


@st.cache_data(show_spinner="Calcolo il piano…")
def get_decision(_config: PlanConfig, key: str):
    return decide(*get_data()[:2], _config)


@st.cache_data(show_spinner="Confronto le alternative…")
def get_alternatives(_config: PlanConfig, key: str):
    return alternatives(*get_data()[:2], _config)


@st.cache_data
def get_facts():
    return demo_facts(*get_data())


def current_decision():
    config = st.session_state.config
    return get_decision(config, repr(config))


# --- State ------------------------------------------------------------------
def availability_options() -> dict[str, tuple[str, str, str]]:
    """Readable label -> (instructor, weekday, band) for every contracted slot."""
    return {f"{info['name']}, {cfg.WEEKDAY_LABELS[day].lower()}, {cfg.BAND_LABELS[band].lower()}": (i, day, band)
            for i, info in cfg.INSTRUCTORS.items()
            for day, bands in info["availability"].items() for band in bands}


def config_to_widgets(config: PlanConfig) -> None:
    """Show in the simulator controls the configuration that is actually applied."""
    state = st.session_state
    state.w_budget = float(config.budget)
    state.w_changes = 64 if config.max_changes is None else config.max_changes
    state.w_day_max = config.max_per_course_day
    state.w_scenario = config.objective_scenario
    state.w_subscribers = round(config.subscriber_share * 100)
    for course in cfg.COURSES:
        state[f"w_min_{course}"] = config.essential_min.get(course, 0)
    state.w_unavailable = [
        label for label, (i, day, band) in availability_options().items()
        if any(i == x and d in (None, day) and b in (None, band) for x, d, b in config.unavailable)]
    state.w_locked = list(config.locked_lessons)


def widgets_to_config() -> PlanConfig:
    state, options = st.session_state, availability_options()
    return PlanConfig(
        budget=float(state.w_budget), max_changes=int(state.w_changes),
        max_per_course_day=int(state.w_day_max), objective_scenario=state.w_scenario,
        subscriber_share=state.w_subscribers / 100,
        essential_min={c: int(state[f"w_min_{c}"]) for c in cfg.COURSES if state[f"w_min_{c}"] > 0},
        unavailable=tuple(options[label] for label in state.w_unavailable),
        locked_lessons=tuple(state.w_locked))


def apply_config(config: PlanConfig, preset: str) -> None:
    st.session_state.config = config
    st.session_state.preset = preset
    config_to_widgets(config)


def preset_base() -> None:
    apply_config(PlanConfig(), "base")


def preset_tuesday() -> None:
    apply_config(tuesday_evening_preset(get_data()[1], PlanConfig()), "tuesday")


def preset_continuity() -> None:
    apply_config(continuity_preset(*get_data()[:2], PlanConfig())[0], "continuity")


def preset_infeasible() -> None:
    apply_config(infeasible_preset(PlanConfig()), "infeasible")


def recalculate() -> None:
    st.session_state.config = widgets_to_config()
    st.session_state.preset = "custom"


def start_presentation() -> None:
    preset_base()
    st.session_state.slide = 0
    st.session_state.page = PRESENTATION


def stop_presentation() -> None:
    st.session_state.page = PAGES[0]


def move_slide(step: int) -> None:
    st.session_state.slide = min(max(st.session_state.slide + step, 0), 5)


# --- Shared blocks ----------------------------------------------------------
def kpi_row(kpis: pd.Series, reference: pd.Series | None = None) -> None:
    """Five KPIs; when a reference is given, deltas use the same definitions."""
    def delta(key, formatter):
        if reference is None:
            return None
        text = formatter(key)
        return None if re.match(r"[+−]?0(\D|$)", text) else text  # no arrow for "no change"

    items = [
        ("Margine di contribuzione", euro(kpis["margin"]),
         delta("margin", lambda k: euro(gap(kpis[k], reference[k]), True)), "normal"),
        ("Spesa variabile", euro(kpis["cost"]),
         delta("cost", lambda k: euro(gap(kpis[k], reference[k]), True)), "off"),
        ("Presenze stimate", f"{kpis['attendance']:.0f}",
         delta("attendance", lambda k: f"{gap(kpis[k], reference[k]):+.0f}".replace("-", "−")), "normal"),
        ("Tasso di occupazione", f"{kpis['occupancy']:.0%}",
         delta("occupancy", lambda k: f"{gap(100 * kpis[k], 100 * reference[k]):+.0f} punti".replace("-", "−")),
         "normal"),
        ("Lezioni", f"{kpis['lessons']:.0f}",
         delta("lessons", lambda k: f"{kpis[k] - reference[k]:+.0f}".replace("-", "−")), "off"),
    ]
    for column, (label, value, change, color) in zip(st.columns(5), items):
        # st.metric needs a plain minus sign to colour negative deltas
        column.metric(label, value, change.replace("−", "-") if change else None, delta_color=color)


def config_summary(config: PlanConfig) -> str:
    """One sentence describing what the plan was asked to respect."""
    essential = ", ".join(f"{cfg.COURSE_LABELS[c]} (min. {n})" for c, n in config.essential_min.items())
    parts = [f"Budget {euro(config.budget)}", f"corsi essenziali: {essential or 'nessuno'}",
             f"al massimo {config.max_changes} lezioni nuove o spostate"]
    if config.unavailable:
        names = sorted({cfg.INSTRUCTOR_LABELS[i] for i, *_ in config.unavailable})
        parts.append(f"assenze: {', '.join(names)}")
    if config.locked_lessons:
        parts.append(f"lezioni da mantenere: {len(config.locked_lessons)}")
    if config.subscriber_share:
        parts.append(f"{config.subscriber_share:.0%} delle presenze già pagate con abbonamento")
    parts.append(f"scenario {cfg.SCENARIO_LABELS[config.objective_scenario].lower()}")
    return "; ".join(parts) + "."


def show_current_feasibility(decision) -> None:
    if decision.current_problems:
        st.warning("**Il palinsesto attuale non è più fattibile con questi vincoli.** I suoi KPI restano solo come "
                   "riferimento.\n\n" + "\n".join(f"- {p}" for p in decision.current_problems))


def show_infeasible(decision) -> None:
    st.error("**Nessun piano rispetta tutti i vincoli.** Nessun vincolo è stato allentato.\n\n"
             + "\n".join(f"- {c}" for c in decision.result.conflicts))


def label_by_id(lesson_id: str) -> str:
    forecasts = get_data()[0].set_index("lesson_id")
    return cfg.lesson_label(forecasts.loc[lesson_id])


def count_changes(changes: pd.DataFrame) -> str:
    """Readable count such as '2 spostate, 6 aggiunte, 5 rimosse'."""
    plural = {"moved": ("spostata", "spostate"), "added": ("aggiunta", "aggiunte"),
              "removed": ("rimossa", "rimosse"), "reassigned": ("riassegnata", "riassegnate")}
    counts = changes["change"].value_counts()
    parts = [f"{counts[k]} {plural[k][int(counts[k] > 1)]}" for k in plural if k in counts]
    return ", ".join(parts) or "nessuna modifica"


def changes_table(changes: pd.DataFrame) -> None:
    """One row per change: what, why, incremental cost, effect on attendance and margin."""
    def detail(lesson_id: str) -> str:
        *_, room, instructor = lesson_id.split("-")
        return f"{cfg.INSTRUCTOR_LABELS[instructor]}, {cfg.ROOM_LABELS[room]}"

    rows = []
    for r in changes.itertuples():
        if r.change == "moved":
            lesson = f"{label_by_id(r.old_id)} → {label_by_id(r.new_id).split(', ')[1]}"
        else:
            lesson = label_by_id(r.new_id or r.old_id)
        people = (f"{detail(r.old_id)} → {detail(r.new_id)}" if r.change == "reassigned"
                  else detail(r.new_id or r.old_id))
        rows.append({
            "kind": CHANGE_LABELS[r.change], "lesson": lesson, "detail": people, "reason": r.reason,
            "cost": number(r.delta_cost, 1, True) + "\u00a0€", "attendance": number(r.delta_attendance, 1, True),
            "margin": number(r.delta_margin, 1, True) + "\u00a0€",
            "value": "obbligata" if pd.isna(r.change_value) else euro(r.change_value)})
    st.html(charts.changes_html(rows))


def calendars(decision) -> None:
    """Before and after, with every change marked by colour and label."""
    changes = decision.changes
    before = {row.old_id: ("out", {"removed": "− Rimossa", "moved": "→ Spostata",
                                   "reassigned": "↺ Riassegnata"}[row.change])
              for row in changes.itertuples() if row.old_id}
    after = {row.new_id: ("in", {"added": "+ Aggiunta", "moved": "→ Spostata qui",
                                 "reassigned": "↺ Riassegnata"}[row.change])
             for row in changes.itertuples() if row.new_id}
    st.subheader("Prima: palinsesto attuale")
    st.html(charts.calendar_html(decision.current, before))
    st.subheader("Dopo: palinsesto proposto")
    st.html(charts.calendar_html(decision.result.plan, after))


def scenario_dataframe(table: pd.DataFrame) -> None:
    shown = table.rename(columns=cfg.SCENARIO_LABELS | {"max_regret": "Rimpianto massimo"})
    st.dataframe(shown.map(euro), **WIDE)


# --- Dashboard pages --------------------------------------------------------
def page_overview() -> None:
    decision = current_decision()
    end = cfg.DECISION_WEEK + pd.Timedelta(days=5)
    st.title(f"La decisione per la settimana {cfg.DECISION_WEEK:%d/%m} – {end:%d/%m/%Y}")
    if not decision.result.feasible:
        show_infeasible(decision)
    else:
        now, best = decision.kpis.loc["current"], decision.kpis.loc["proposed"]
        st.info(f"**Proposta da approvare: {count_changes(decision.changes)}.** Il margine di contribuzione stimato "
                f"passa da {euro(now['margin'])} a {euro(best['margin'])}, con una spesa di {euro(best['cost'])} su un "
                f"budget di {euro(decision.config.budget)}. È una stima su dati simulati: leggi i limiti in "
                "«Model & Evidence» prima di usarla.")
    st.caption("Impostazioni: " + config_summary(decision.config))
    st.subheader("KPI del piano attuale")
    kpi_row(decision.kpis.loc["current"])
    show_current_feasibility(decision)
    if decision.result.feasible:
        st.subheader("KPI del piano proposto, differenza rispetto all'attuale")
        kpi_row(decision.kpis.loc["proposed"], decision.kpis.loc["current"])
        st.button("Vedi le modifiche una per una", on_click=lambda: st.session_state.update(page=PAGES[2]))

    st.subheader("Quali lezioni di oggi coprono i propri costi")
    lessons = add_economics(decision.current, decision.config.objective_scenario, decision.config.subscriber_share)
    below = lessons[lessons["margin"] < 0]
    st.write(f"{len(below)} lezioni su {len(lessons)} restano sotto i costi variabili. Insieme riducono il margine "
             f"settimanale di {euro(-below['margin'].sum())}. Non vanno tagliate in automatico: alcune possono servire "
             "a garantire continuità agli iscritti.")
    st.plotly_chart(charts.margin_by_lesson(lessons), **WIDE)
    with st.expander("Vedi i dati in tabella"):
        table = lessons.sort_values("margin")
        st.dataframe(pd.DataFrame({
            "Lezione": [cfg.lesson_label(r) for _, r in table.iterrows()],
            "Presenze stimate": table["attendance"].round(1), "Posti": table["capacity"],
            "Costo (€)": table["lesson_cost"], "Margine (€)": table["margin"].round(1)}), hide_index=True, **WIDE)


def page_simulator() -> None:
    if "w_budget" not in st.session_state:  # widget state is dropped when the page is left
        config_to_widgets(st.session_state.config)
    st.title("Che cosa succede se…")
    st.write("Parti da un caso pronto, oppure cambia i controlli e premi «Ricalcola il piano».")
    absent = get_facts()["absent_name"]
    c1, c2, c3, c4 = st.columns(4)
    c1.button("Situazione di partenza", on_click=preset_base, **WIDE)
    c2.button(f"{absent} assente martedì sera", on_click=preset_tuesday, **WIDE)
    c3.button("Corso mantenuto per continuità", on_click=preset_continuity, **WIDE)
    c4.button("Nessun istruttore di posturale", on_click=preset_infeasible, **WIDE)

    current = get_data()[1]
    with st.form("simulator"):
        left, right = st.columns(2, gap="large")
        with left:
            st.slider("Budget settimanale (€)", 0.0, 3000.0, step=50.0, key="w_budget", format="%.0f")
            st.multiselect("Istruttori non disponibili", list(availability_options()), key="w_unavailable",
                           placeholder="Scegli istruttore, giorno e fascia")
            st.multiselect("Lezioni attuali da mantenere comunque", list(current["lesson_id"]), key="w_locked",
                           format_func=label_by_id, placeholder="Nessuna")
            st.selectbox("Scenario di domanda su cui ottimizzare", cfg.SCENARIOS, key="w_scenario",
                         format_func=cfg.SCENARIO_LABELS.get)
        with right:
            st.markdown("**Corsi obbligatori: lezioni minime a settimana** (0 = non obbligatorio)")
            for column, course in zip([*st.columns(3), *st.columns(3)], cfg.COURSES):
                column.number_input(cfg.COURSE_LABELS[course], 0, 15, key=f"w_min_{course}")
            st.slider("Massimo di lezioni nuove, spostate o riassegnate", 0, 64, key="w_changes",
                      help="Limita quanto il palinsesto cambia per gli iscritti in una sola settimana.")
            st.slider("Massimo di lezioni dello stesso corso in un giorno", 1, 6, key="w_day_max",
                      help="Il modello stima ogni lezione da sola: troppe lezioni uguali nello stesso giorno si "
                           "toglierebbero iscritti a vicenda.")
            st.slider("Presenze già pagate con abbonamento (%)", 0, 100, step=5, key="w_subscribers",
                      help="Riempiono la sala ma non generano un nuovo incasso.")
        st.form_submit_button("Ricalcola il piano", type="primary", on_click=recalculate, **WIDE)

    decision = current_decision()
    st.header("Risultato")
    st.caption("Impostazioni applicate: " + config_summary(decision.config))
    show_current_feasibility(decision)
    if not decision.result.feasible:
        show_infeasible(decision)
        return
    kpi_row(decision.kpis.loc["proposed"], decision.kpis.loc["current"])
    st.caption("Le differenze sono rispetto al palinsesto attuale, con le stesse ipotesi.")
    if decision.config.locked_lessons:
        free = get_decision(*_with_key(replace(decision.config, locked_lessons=(),
                                               essential_min=PlanConfig().essential_min)))
        if free.result.feasible:
            cost = gap(free.kpis.loc["proposed", "margin"], decision.kpis.loc["proposed", "margin"])
            st.info(f"**Le lezioni che vuoi mantenere costano {euro(cost)} di margine stimato a settimana** rispetto "
                    "al piano libero con i minimi di partenza. Sta a te decidere se la continuità vale questa cifra.")
    if decision.config.subscriber_share > 0:
        st.warning("Con una quota di abbonati il margine per presenza cala e il piano tende a tagliare lezioni. Il "
                   "valore di trattenere un abbonato qui non è misurato: non usare questo scenario da solo per ridurre "
                   "l'offerta.")
    st.subheader("Quanto regge il piano se la domanda cambia")
    show_sensitivity(decision)


def _with_key(config: PlanConfig) -> tuple[PlanConfig, str]:
    return config, repr(config)


def show_sensitivity(decision, extra: dict | None = None) -> None:
    plans = get_alternatives(*_with_key(decision.config)) | (extra or {})
    table = robustness(plans, decision.config.subscriber_share)
    st.plotly_chart(charts.scenario_ranges(table), **WIDE)
    st.caption("«Ottimo centrale» è il piano migliore se la domanda è quella prevista, «Ottimo prudente» se è più bassa.")
    best = table["max_regret"].idxmin()
    st.write(f"**{best}** ha il rimpianto massimo più basso: nel caso peggiore perde {euro(table['max_regret'].min())} "
             "rispetto al migliore dei piani a confronto.")
    with st.expander("Vedi i dati in tabella"):
        scenario_dataframe(table)
        st.caption("Gli scenari spostano tutte le lezioni insieme usando il 20° e l'80° percentile degli errori "
                   "storici fuori campione. Per il totale settimanale sono quindi prove di stress, non intervalli di "
                   "confidenza.")


def page_comparison() -> None:
    decision = current_decision()
    st.title("Prima e dopo: che cosa cambia e perché")
    st.caption("Impostazioni: " + config_summary(decision.config))
    show_current_feasibility(decision)
    if not decision.result.feasible:
        show_infeasible(decision)
        return
    kpi_row(decision.kpis.loc["proposed"], decision.kpis.loc["current"])
    st.subheader(f"Ragioni della raccomandazione: {count_changes(decision.changes)}")
    if len(decision.changes):
        changes_table(decision.changes)
        st.caption("**Valore della modifica:** margine settimanale che perdi se rifiuti solo quella modifica e il resto "
                   "viene riottimizzato. Può superare la variazione di margine, perché la lezione di prima rioccupa "
                   "budget, sala e istruttore. **Spostata:** abbina una lezione tolta e una aggiunta dello stesso corso, "
                   "partendo dagli orari più vicini. Le variazioni sommate danno la differenza tra i KPI dei due piani.")
    st.subheader("Compromessi da valutare prima di approvare")
    show_tradeoffs(decision)
    calendars(decision)


def show_tradeoffs(decision) -> None:
    changes, plan = decision.changes, decision.result.plan
    leaving = changes[(changes["change"] == "removed") | changes["new_audience"].astype(bool)]
    people = decision.current[decision.current["lesson_id"].isin(leaving["old_id"])]["attendance_central"].sum()
    uncertain = changes[(changes["new_id"] != "") & (changes["evidence"] != "solid")]
    counts = pd.DataFrame({"now": decision.current["course"].value_counts(),
                           "next": plan["course"].value_counts()}).fillna(0).astype(int)
    fewer = [f"{cfg.COURSE_LABELS[c]} da {r.now} a {r.next}" for c, r in counts.iterrows() if r.next < r.now]
    hours = pd.DataFrame({"now": decision.current["instructor_id"].value_counts(),
                          "next": plan["instructor_id"].value_counts()}).fillna(0).astype(int)
    shifts = [f"{cfg.INSTRUCTOR_LABELS[i]} da {r.now} a {r.next}" for i, r in hours.iterrows()
              if abs(r.next - r.now) >= 2]
    prudent = robustness({"Attuale": decision.current, "Proposto": plan}, decision.config.subscriber_share)["prudent"]
    lines = [
        f"**Iscritti da avvisare:** circa {people:.0f} presenze a settimana sono in lezioni rimosse o spostate in "
        "un'altra fascia. Il modello non sa quante persone cambieranno orario e quante smetteranno di venire.",
        f"**Corsi con meno lezioni:** {', '.join(fewer) or 'nessuno'}.",
        f"**Istruttori con almeno due lezioni di differenza:** {', '.join(shifts) or 'nessuno'}.",
        f"**Stime con poco storico:** {len(uncertain)} delle nuove collocazioni. Prevedere le presenze in un orario "
        "nuovo non prova che spostare il corso funzionerà.",
        f"**Se la domanda delude:** nello scenario prudente il piano proposto rende {euro(prudent['Proposto'])}, quello "
        f"attuale {euro(prudent['Attuale'])}."]
    st.markdown("\n".join(f"- {line}" for line in lines))


def selection_sentence(metrics: dict) -> str:
    cv, test = metrics["mae_cv"], metrics["mae_test"]
    if metrics["selected_method"] == "ml":
        return (f"**Nel simulatore si usa il modello ML.** Batte la baseline sia in validazione "
                f"({number(cv['ml'], 2)} contro {number(cv['baseline'], 2)} persone per lezione) sia nel test finale "
                f"({number(test['ml'], 2)} contro {number(test['baseline'], 2)}). Il vantaggio è contenuto.")
    return (f"**Il modello ML non supera la baseline, quindi il simulatore usa la baseline.** Validazione: ML "
            f"{number(cv['ml'], 2)}, baseline {number(cv['baseline'], 2)}. Test: ML {number(test['ml'], 2)}, baseline "
            f"{number(test['baseline'], 2)}.")


def losing_groups(metrics: dict) -> list[str]:
    """Groups where the ML model does worse than the baseline on the test period."""
    labels = {"mae_test_by_course": cfg.COURSE_LABELS, "mae_test_by_band": cfg.BAND_LABELS,
              "mae_test_by_depth": {k: f"storico {v.split(' (')[0].lower()}" for k, v in DEPTH_LABELS.items()}}
    return [names[r["group"]] for key, names in labels.items() for r in metrics[key] if r["ml"] > r["baseline"]]


def page_evidence() -> None:
    metrics = get_data()[2]
    history, latent, predictions = get_evidence()
    st.title("Quanto possiamo fidarci delle stime")
    st.info(selection_sentence(metrics))
    losing = losing_groups(metrics)
    if losing:
        st.write(f"Nel test il modello fa peggio della baseline in questi gruppi: **{', '.join(losing)}**. "
                 "In questi casi tratta le stime con più prudenza.")
    tabs = st.tabs(["Baseline e ML", "Scenari e storico", "Domanda nascosta", "Verifica del piano",
                    "Qualità dei dati e limiti"])
    with tabs[0]:
        st.subheader("Errore nel tempo")
        st.plotly_chart(charts.mae_bars(metrics["mae_by_split"], SPLIT_LABELS), **WIDE)
        st.caption("Tra parentesi il numero di lezioni. Ogni finestra usa un modello addestrato solo su lezioni già "
                   "svolte alla data della prima decisione. La baseline è la media storica per corso e fascia oraria; "
                   "con meno di 5 lezioni usa la media del corso, poi quella generale.")
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Test per tipologia di corso")
            st.plotly_chart(charts.mae_bars(metrics["mae_test_by_course"], cfg.COURSE_LABELS), **WIDE)
        with right:
            st.subheader("Test per fascia oraria")
            order = list(cfg.BAND_LABELS)
            rows = sorted(metrics["mae_test_by_band"], key=lambda r: order.index(r["group"]))
            st.plotly_chart(charts.mae_bars(rows, cfg.BAND_LABELS), **WIDE)
        st.subheader("Settimane di test")
        st.plotly_chart(charts.weekly_test_lines(predictions), **WIDE)
        st.caption(f"Errore medio con segno nel test: baseline {number(metrics['bias_test']['baseline'], 1, True)}, ML "
                   f"{number(metrics['bias_test']['ml'], 1, True)} persone per lezione. Un valore negativo indica una "
                   "sottostima.")
        with st.expander("Vedi le finestre di validazione in tabella"):
            windows = pd.DataFrame(metrics["windows"]).merge(
                pd.DataFrame(metrics["mae_by_split"]), left_on="split", right_on="group")
            st.dataframe(pd.DataFrame({
                "Periodo": windows["split"].map(SPLIT_LABELS), "Addestrato fino al": windows["train_until"],
                "Lezioni di training": windows["train_rows"], "Valutato dal": windows["from"], "al": windows["to"],
                "Lezioni valutate": windows["rows"], "MAE baseline": windows["baseline"].round(2),
                "MAE ML": windows["ml"].round(2)}), hide_index=True, **WIDE)
    with tabs[1]:
        st.subheader("Errore in base a quanto storico ha lo slot")
        left, right = st.columns(2, gap="large")
        order = list(DEPTH_LABELS)
        for column, key, title in ((left, "mae_cv_by_depth", "Validazione"), (right, "mae_test_by_depth", "Test")):
            rows = sorted(metrics[key], key=lambda r: order.index(r["group"]))
            column.markdown(f"**{title}**")
            column.plotly_chart(charts.mae_bars(rows, DEPTH_LABELS), key=key, **WIDE)
        st.subheader("Come sono costruiti gli scenari")
        st.write("Alla stima centrale si aggiungono il 20° e l'80° percentile degli errori di validazione, separati per "
                 "profondità dello storico. Non sono intervalli di confidenza.")
        st.dataframe(pd.DataFrame([
            {"Storico dello slot": DEPTH_LABELS[d], "Errori usati": o["n"],
             "Scarto prudente": number(o["prudent"], 1, True), "Scarto favorevole": number(o["favourable"], 1, True)}
            for d, o in metrics["scenario_offsets"].items()]), hide_index=True, **WIDE)
        check = metrics["scenario_check_test"]
        st.write(f"Controllo sul test: {check['inside']:.0%} delle lezioni è finito tra prudente e favorevole, "
                 f"{check['below']:.0%} sotto e {check['above']:.0%} sopra.")
        forecasts = get_data()[0]
        share = (forecasts["history_depth"] == "new").mean()
        st.write(f"Delle {len(forecasts)} combinazioni candidate, il {share:.0%} è in uno slot quasi mai provato.")
    with tabs[2]:
        st.subheader("Una lezione al completo non dice quante persone sono rimaste fuori")
        st.plotly_chart(charts.hidden_demand(history, latent), **WIDE)
        st.write("La domanda latente esiste solo perché i dati sono simulati. Il modello non la riceve e la stima delle "
                 "presenze resta limitata dai posti: in un centro reale servirebbe una lista d'attesa.")
    with tabs[3]:
        st.subheader("Il piano rende davvero quanto promette?")
        facts = get_facts()
        st.write(f"Con dati sintetici possiamo controllarlo. Sul caso di partenza il guadagno stimato è "
                 f"**{euro(facts['estimated_gain'], True)}** a settimana; nel mondo simulato è "
                 f"**{euro(facts['simulated_gain'], True)}**.")
        st.plotly_chart(charts.audit_bars(facts["audit"]), **WIDE)
        st.write("Il motivo: l'ottimizzatore sceglie le lezioni con la stima più alta, quindi anche quelle "
                 "sovrastimate per caso. In più una lezione nuova parte piano. Questa verifica non entra nelle "
                 "previsioni né nei piani.")
    with tabs[4]:
        quality = metrics["data_quality"]
        st.subheader("Qualità dei dati")
        st.dataframe(pd.DataFrame([
            ("Lezioni svolte nello storico", f"{quality['rows']}"),
            ("Periodo", f"{quality['from']} / {quality['to']}"),
            ("Registri presenze mancanti (esclusi dal modello)", f"{quality['missing_attendance']}"),
            ("Record duplicati", f"{quality['duplicate_records']}"),
            ("Presenze oltre la capienza", f"{quality['attendance_above_capacity']}"),
            ("Presenze oltre le prenotazioni", f"{quality['attendance_above_bookings']}"),
            ("Lezioni al completo", f"{quality['sold_out_rate']:.0%}")], columns=["Controllo", "Esito"]),
            hide_index=True, **WIDE)
        st.subheader("Limiti")
        st.markdown(
            "- **Dati sintetici.** Prezzi, costi e domanda sono ipotesi. I risultati mostrano il metodo, non un "
            "beneficio reale.\n"
            "- **Previsione, non causalità.** Il modello descrive le presenze negli orari scelti in passato. Non prova "
            "che spostare una lezione sposti gli iscritti.\n"
            "- **Lezioni indipendenti.** Non è stimato quanto una lezione tolga iscritti a un'altra: i limiti per "
            "orario e per giorno riducono il problema, non lo risolvono.\n"
            "- **Una settimana alla volta.** Il piano non considera contratti, riposi o preferenze degli istruttori.\n"
            "- **Margine di contribuzione, non utile.** Affitto, personale fisso e tasse sono esclusi.")


# --- Presentation -----------------------------------------------------------
def canvas_blocks() -> list[tuple[str, str]]:
    """Read the nine block summaries from the single source, docs/business_model_canvas.md."""
    text = (cfg.DOCS_DIR / "business_model_canvas.md").read_text(encoding="utf-8")
    return re.findall(r"^## \d\. (.+?)\n\*\*In breve:\*\* (.+?)$", text, flags=re.M)


def slide_problem() -> None:
    now = get_facts()["base"].kpis.loc["current"]
    current = add_economics(get_data()[1])
    below = int((current["margin"] < 0).sum())
    st.write(f"Ogni giovedì il responsabile operativo del {cfg.CLUB_NAME}, centro fittizio di Bologna, pubblica il "
             "palinsesto della settimana dopo.")
    for column, (value, label) in zip(st.columns(4), [
            (f"{now['lessons']:.0f}", "Lezioni a settimana"),
            (f"{now['occupancy']:.0%}", "Posti occupati (stima)"),
            (f"{below}", "Lezioni sotto i costi variabili"),
            (f"{current['sold_out_rate'].max():.0%}", "Al completo, fascia di punta")]):
        column.metric(label, value)
    st.subheader("Sa com'è andata. Non sa che cosa cambiare, né quanto costa cambiarlo.")
    tags = {r.lesson_id: ("err", "Sotto i costi") for r in current.itertuples() if r.margin < 0}
    tags |= {r.lesson_id: ("in", f"Al completo nel {r.sold_out_rate:.0%}") for r in current.itertuples()
             if r.sold_out_rate >= HIGH_SOLD_OUT_RATE}
    st.html(charts.calendar_html(current, tags))
    st.caption("«Al completo»: quota di lezioni passate senza più posti, per corso e fascia oraria.")


def slide_decision() -> None:
    left, right = st.columns(2, gap="large")
    left.subheader("Che cosa può decidere")
    left.markdown("- Mantenere una lezione\n- Spostarla in un altro orario\n- Aggiungerne una\n- Rimuoverla\n"
                  "- Imporre un corso, anche se rende poco")
    right.subheader("Che cosa non può violare")
    right.markdown(f"- Budget di {euro(PlanConfig().budget)} a settimana\n- Una lezione per sala e per istruttore alla "
                   "volta\n- Qualifiche e disponibilità degli istruttori\n- Posti delle sale\n- Minimo di lezioni per i "
                   "corsi essenziali")
    st.info("**Obiettivo:** il massimo margine di contribuzione stimato, cioè ricavi stimati meno costi variabili. "
            "Se nessun piano è possibile, il sistema spiega il conflitto.")


def slide_data() -> None:
    metrics = get_data()[2]
    test = metrics["mae_test"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.plotly_chart(charts.weekly_test_lines(get_evidence()[2]), **WIDE)
    with right:
        c1, c2 = st.columns(2)
        c1.metric("Errore baseline", number(test["baseline"], 1), help="MAE in persone per lezione, test finale")
        c2.metric("Errore modello ML", number(test["ml"], 1), help="MAE in persone per lezione, test finale")
        st.markdown(f"- {metrics['data_quality']['rows']} lezioni sintetiche in 18 mesi\n"
                    "- Solo informazioni note il giovedì della decisione\n"
                    f"- Test su {test['n']} lezioni non usate per l'addestramento\n"
                    "- Una lezione al completo nasconde la domanda in eccesso")
    st.write(selection_sentence(metrics))


def slide_demo() -> None:
    absent = get_facts()["absent_name"]
    c1, c2 = st.columns([2, 1])
    c1.button(f"Togli {absent} il martedì sera e ricalcola", type="primary", on_click=preset_tuesday, **WIDE)
    c2.button("Torna all'organico completo", on_click=preset_base, **WIDE)
    decision = current_decision()
    show_current_feasibility(decision)
    if not decision.result.feasible:
        show_infeasible(decision)
        return
    kpi_row(decision.kpis.loc["proposed"], decision.kpis.loc["current"])
    if st.session_state.preset == "tuesday":
        tags = {row.new_id: ("in", CHANGE_LABELS[row.change]) for row in decision.changes.itertuples() if row.new_id}
        tuesday = decision.result.plan[decision.result.plan["weekday"] == "TUE"]
        st.subheader("Martedì dopo il ricalcolo")
        rows = tuesday.assign(
            Orario=tuesday["start_time"], Corso=tuesday["course"].map(cfg.COURSE_LABELS),
            Istruttore=tuesday["instructor_id"].map(cfg.INSTRUCTOR_LABELS),
            Sala=tuesday["room_id"].map(cfg.ROOM_LABELS),
            Presenze=tuesday["attendance_central"].round(1), Posti=tuesday["capacity"],
            Modifica=[tags.get(i, ("", "Invariata"))[1] for i in tuesday["lesson_id"]])
        st.dataframe(rows[["Orario", "Corso", "Istruttore", "Sala", "Presenze", "Posti", "Modifica"]],
                     hide_index=True, **WIDE)
        facts = get_facts()
        loss = gap(facts["base"].kpis.loc["proposed", "margin"], decision.kpis.loc["proposed", "margin"])
        st.write(f"Su tutta la settimana: {count_changes(decision.changes)}. Rispetto al piano migliore con l'organico "
                 f"completo, l'assenza costa **{euro(loss)}** di margine stimato.")
    else:
        st.write(f"Piano proposto con tutti gli istruttori: {count_changes(decision.changes)}.")


def slide_alternatives() -> None:
    facts = get_facts()
    c1, c2 = st.columns([2, 1])
    c1.button("Mantieni il corso per continuità", type="primary", on_click=preset_continuity, **WIDE)
    c2.button("Torna al piano libero", on_click=preset_base, **WIDE)
    locked = st.session_state.preset == "continuity"
    extra = {"Con corso mantenuto": facts["locked"].result.plan} if locked else {}
    show_sensitivity(facts["base"], extra)
    if locked:
        st.info(f"Il manager mantiene {facts['locked_label']}: {number(facts['locked_attendance'])} presenze stimate, "
                f"margine {euro(facts['locked_margin'])}. **La scelta costa {euro(facts['continuity_cost'])} di margine "
                "stimato a settimana.** L'ottimizzatore non può dire se la continuità vale questa cifra: può solo mostrarla.")
    st.caption("Confronto con l'organico completo e il budget di partenza.")


def slide_canvas() -> None:
    st.write("**Lo usa** il responsabile operativo. **Lo compra** il titolare o il responsabile di catena.")
    blocks = canvas_blocks()
    for start in range(0, 9, 3):
        for column, (title, text) in zip(st.columns(3), blocks[start:start + 3]):
            with column.container(border=True, height="stretch"):
                st.markdown(f"**{title}**  \n{text}")
    facts = get_facts()
    st.subheader("Pilota: 12 settimane, una sede")
    left, right = st.columns(2, gap="large")
    left.markdown("- **Settimane 1-3:** dati, vincoli, baseline\n- **Settimane 4-7:** il sistema propone, il manager "
                  "decide come sempre\n- **Settimane 8-12:** il manager approva poche modifiche, e le misuriamo")
    right.markdown(f"- **Già simulato:** guadagno stimato {euro(facts['estimated_gain'], True)} a settimana, "
                   f"{euro(facts['simulated_gain'], True)} nel mondo simulato\n- **Da misurare:** margine reale, tempo "
                   "risparmiato, iscritti che restano\n- **Da validare:** prezzo di avvio e canone")


SLIDES = [slide_problem, slide_decision, slide_data, slide_demo, slide_alternatives, slide_canvas]


def page_presentation() -> None:
    st.html("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
            "[data-testid='stExpandSidebarButton']{display:none}"
            ".stMain [data-testid='stMarkdown'] :is(p,li){font-size:1.1rem}</style>")
    index = st.session_state.slide
    step = pitch_steps(get_facts())[index]
    back, forward, _, notes, leave = st.columns([1, 1, 3, 1.6, 1.2], vertical_alignment="center")
    back.button("Indietro", on_click=move_slide, args=(-1,), disabled=index == 0, **WIDE)
    forward.button("Avanti", on_click=move_slide, args=(1,), disabled=index == 5, type="primary", **WIDE)
    show_notes = notes.toggle("Note del relatore", key="notes")
    leave.button("Esci", on_click=stop_presentation, **WIDE)
    st.progress((index + 1) / 6)
    st.title(f"{index + 1}. {step['title']}", anchor=False)
    if show_notes:
        st.success(f"**{step['time']}. Clic:** {step['click']}\n\n**Da dire:** {step['say']}")
    SLIDES[index]()


# --- Navigation -------------------------------------------------------------
def main() -> None:
    state = st.session_state
    state.setdefault("config", PlanConfig())
    state.setdefault("preset", "base")
    state.setdefault("slide", 0)
    state.setdefault("page", PAGES[0])
    if state.page == PRESENTATION:
        page_presentation()
        return
    with st.sidebar:
        st.header("Sport Club Decision Lab")
        # The radio has its own key: Streamlit drops widget state when the widget is not shown
        state.w_page = state.page
        st.radio("Schermata", PAGES, key="w_page", label_visibility="collapsed",
                 on_change=lambda: state.update(page=state.w_page))
        st.button("Avvia la presentazione", on_click=start_presentation, type="primary", **WIDE)
        st.caption(f"{cfg.CLUB_NAME}, caso fittizio. Tutti i dati sono sintetici.")
    {PAGES[0]: page_overview, PAGES[1]: page_simulator, PAGES[2]: page_comparison,
     PAGES[3]: page_evidence}[state.page]()


main()
