"""AlphaZero an Hex: Was bringt ein Netz der Suche? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Baumsuche, die nur Zufallsläufe kennt (UCT), gegen dieselbe Suche, die ein Netz fragt (PUCT). Das Netz hat ausschließlich aus Partien gegen sich selbst gelernt.
Die Partienserien sind vorgerechnet (`azh_daten.json`, Erzeuger `tools/azh_messen.py`); die Stellungsanalyse in Experiment 1 wird live gerechnet (reines numpy).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import azh_constants as C
import azh_daten as D
import azh_evaluation as ev
from azh_daten import ganz, komma, paar
from azh_layout import dunkles_design, kopf_css
from azh_pdf_export import bericht
from azh_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from azh_visualization import figur_anteile, figur_partie, figur_sims, figur_training

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="AlphaZero an Hex – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _stellung(partie, zug, sims):
    return ev.analyse_stellung(partie, zug, sims)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in azh_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔷 AlphaZero an Hex: Was bringt ein Netz der Suche?")

st.markdown(
    """
Eine **Baumsuche** probiert Zugfolgen aus, bevor sie zieht. Ohne Vorwissen schätzt sie den Wert einer Stellung mit **Zufallsläufen**: Sie spielt blind zu Ende und zählt, wer gewinnt. Hier fragt sie
stattdessen ein **neuronales Netz**, welche Züge sich lohnen und wer vorne liegt. Das Netz hat **nur aus Partien gegen sich selbst** gelernt. Diese Demo misst, wie viel das bringt, gemessen am
Brettspiel **Hex** (6×6).

Weiter unten: **Von Hand: eine Auswahl**, die Experimente **Was sieht die Suche?** und **Netz gegen Zufallsläufe**, dann **Wo die Annahmen enden** und die **Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleiche-zeit-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Baumsuche probiert Zugfolgen aus, bevor sie zieht. Die eine Art spielt dafür mit Zufallszügen zu Ende und zählt, wer gewinnt. Die andere fragt ein Netz, das aus Partien gegen sich selbst gelernt hat, welche Züge sich lohnen und wer vorn liegt. Das Netz lenkt die Suche, kostet aber bei jedem Versuch mehr Rechenzeit. Darum kommt es darauf an, womit man vergleicht: mit gleich vielen Versuchen für beide Seiten oder mit etwa gleich langer Rechenzeit. Diese Demo zeigt beides am Brettspiel Hex. Wie viel länger ein Versuch mit Netz dauert, hängt von Programm und Rechner ab.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/gleiche-zeit-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert AlphaZero an Hex", expanded=True):
    st.markdown(
        f"""
1. **Hex:** Zwei Spieler setzen abwechselnd Steine auf ein Rautenbrett mit sechseckigen Feldern. **Rot** will oben mit unten verbinden, **Blau** links mit rechts. Es gibt kein Unentschieden, Steine werden
nicht bewegt oder geschlagen.
2. **Suche ohne Netz (UCT):** Die Suche baut einen Baum der möglichen Zugfolgen. Jeder **Durchlauf** (Simulation) geht den Baum hinab und spielt von dort zu Ende; häufig besuchte Züge bekommen einen eigenen Knoten.
Die Gewinnanteile entscheiden, welche Äste öfter besucht werden. Die starke Fassung dieser Demo nutzt zusätzlich **RAVE** (jedes im Zufallslauf später belegte Feld zählt auch für den Zug darauf) und
eine **Brückenantwort** (Hex-Kenntnis von außen).
3. **Netz:** Es bekommt das Brett und liefert zweierlei: eine **Zugbewertung** (welche Felder lohnen sich) und eine **Bewertung** zwischen −1 und +1 (wer liegt vorn).
4. **Suche mit Netz (PUCT):** Statt Zufallsläufen fragt die Suche an jedem neuen Knoten das Netz. Die Zugbewertung lenkt, wohin sie zuerst schaut; die Bewertung ersetzt das Zu-Ende-Spielen.
5. **Lernen:** Das Netz spielt Partien gegen sich selbst, jeder Zug mit {64} Simulationen. Gelernt wird, die Zugbewertung an die Besuchsanteile der Suche anzugleichen und die Bewertung an den Ausgang der Partie.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Experiment 1: Stellung")
    partie = st.selectbox("Partie", options=list(range(C.E1_PARTIEN)), key="partie_wahl", format_func=lambda i: f"Partie {i + 1}",
                          help="Vier gespeicherte Partien des fertigen Netzes gegen UCT stark (128 Simulationen). Sie liefern die Stellungen.")
    zug = st.slider("Gespielte Züge", *bounds("zug_slider"), key="zug_slider",
                    help="So viele Züge der Partie sind gesetzt. Ein Wert über die Partielänge hinaus zeigt die letzte Stellung vor dem Ende.")
    sims = st.select_slider("Simulationen je Suche", options=C.E1_SIMS, key="sims_wahl", format_func=ganz)
    st.header("⚙️ Experiment 2: Partienserien")
    sims2 = st.select_slider("Simulationen je Zug (beide Seiten)", options=C.SIMS_WERTE, key="sims2_wahl", format_func=ganz)
    marke = st.select_slider("Trainingsstand (Partien gegen sich selbst)", options=C.MARKEN, key="marke_wahl", format_func=ganz)
    gegner = st.radio("Gegner ohne Netz", options=list(C.GEGNER), key="gegner_wahl", format_func=C.GEGNER_NAMEN.get)

sync_query_params({"partie_wahl": partie, "zug_slider": zug, "sims_wahl": sims, "sims2_wahl": sims2, "marke_wahl": marke, "gegner_wahl": gegner})

partie, zug, sims, sims2, marke = int(partie), int(zug), int(sims), int(sims2), int(marke)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.caption(f"Punkte des Netzes in Prozent (Anteil gewonnener Partien; 50 % wäre gleich stark), Mittel aus zwei Zufalls-Seeds, Stand {ganz(marke)} Partien, {C.GEGNER_NAMEN[gegner]}.")
spalten = st.columns(len(C.SIMS_WERTE))
for spalte, s in zip(spalten, C.SIMS_WERTE):
    je = D.punkte_je_seed(marke, s, gegner)
    spalte.metric(f"{ganz(s)} Simulationen je Zug", f"{komma(sum(je) / len(je))} %")
    spalte.caption(f"Seed 1 / 2: {paar(je)}")

st.markdown("## ❓ Kernfrage: Was bringt ein Netz der Suche?")
klein, gross = C.SIMS_WERTE[0], C.SIMS_WERTE[-1]
fertig = C.MARKEN[-1]
ohne = [D.ohne_suche(s, C.MARKEN[-1], "stark")["punkte"] for s in C.SEEDS]
st.markdown(f"Die Antwort gilt für das **fertige Netz** ({ganz(fertig)} Partien), unabhängig vom Trainingsstand, den Sie links wählen.")
kern_art, kern_text = ev.verdict_kern(D.punkte_je_seed(C.MARKEN[-1], klein, "stark"), D.punkte_je_seed(C.MARKEN[-1], gross, "stark"), klein, gross, ohne, C.SIMS_OHNE_SUCHE)
getattr(st, kern_art)(kern_text)
zeit_art, zeit_text = ev.verdict_zeit([(s, D.faktor(s)["sims_uct"], D.zeitgleich_je_seed(fertig, s)) for s in C.SIMS_WERTE])
getattr(st, zeit_art)(zeit_text)
frueh = [D.zeitgleich_je_seed(C.MARKEN[0], s) for s in C.SIMS_WERTE]
if max(v for p in frueh for v in p) < 50:
    werte = ", ".join(f"{ganz(s)}: {paar(p)} %" for s, p in zip(C.SIMS_WERTE, frueh))
    st.markdown(f"**Ein kaum gelerntes Netz liegt bei gleicher Zeit hinten:** nach {ganz(C.MARKEN[0])} Partien holt es mit keinem der drei Budgets die Hälfte der Punkte (Netz-Simulationen und Punkte, Zufalls-Seed 1 / 2: {werte}).")
st.table([{"Simulationen des Netzes": ganz(s), "Suche ohne Netz mit gleicher Zahl: Punkte des Netzes": f"{paar(D.punkte_je_seed(fertig, s, 'stark'))} %",
           "Durchläufe ohne Netz bei etwa gleicher Zeit": ganz(D.faktor(s)["sims_uct"]), "dann: Punkte des Netzes": f"{paar(D.zeitgleich_je_seed(fertig, s))} %"} for s in C.SIMS_WERTE])
st.caption(f"Fertiges Netz (Stand {ganz(fertig)} Partien), Gegner UCT stark, Zufalls-Seed 1 / 2. 200 Partien je Wert und Netz: 100 Eröffnungen mit 2 Zufallssteinen, jede zweimal mit getauschten Seiten. "
           "„Etwa gleiche Zeit“ heißt: je Zug eine Stellung auf einem Prozessorkern dieses Rechners, das Netz in numpy, die Suche ohne Netz in reinem Python. Mit anderem Code oder Rechner verschiebt sich dieser Faktor.")

# Der PDF-Bericht sammelt die Verdikte, die weiter unten entstehen; er wird erst auf Klick erzeugt.
pdf_bereich = st.container()

st.markdown("---")

# --- Von Hand -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Von Hand: welchen Zug schaut die Suche als Nächstes an?")
st.markdown(
    "Die Suche mit Netz wählt an jedem Knoten den Zug mit dem größten Wert aus **bisherigem Ergebnis Q** plus **Erkundung U**. U ist groß, wenn das Netz viel von dem Zug hält (**P**) und er "
    "noch selten besucht wurde (**N**). Ein Knoten mit drei Zügen, nach 20 Besuchen (Zahlen frei gewählt):"
)
hand = ev.hand_beispiel()
st.table([{"Zug": z["zug"], "P (Netz)": komma(z["p"], 2), "N (Besuche)": z["n"], "Q (mittleres Ergebnis)": komma(z["q"], 2), "U": komma(z["u"], 2), "Q + U": komma(z["q"] + z["u"], 2)} for z in hand["zeilen"]])
st.markdown(f"Als Nächstes wird **{hand['beste']}** besucht. Der Zug mit der besten bisherigen Bilanz Q ist {hand['beste_q']}; die Erkundung U zieht die Suche hier zum Zug {hand['beste']}, den sie erst einmal besucht hat, "
            f"obwohl das Netz weniger von ihm hält als von den beiden anderen. (U = {komma(hand['c'], 1)} · P · √({hand['gesamt']} + 1) / (1 + N))")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was sieht die Suche?")
st.caption(f"Regler: Partie, gespielte Züge, Simulationen. Netz mit Zufalls-Seed {C.E1_SEED} nach {ganz(C.E1_MARKE)} Partien; der Gegner ohne Netz ist UCT stark.")
with st.spinner("Beide Suchen rechnen …"):
    a = _stellung(partie, zug, sims)
am_zug = "Rot" if a["am_zug"] == 0 else "Blau"
st.markdown(f"**{am_zug}** ist am Zug, {a['k']} Steine liegen. Die Zahlen sind die Besuchsanteile in Prozent; der gewählte Zug ist schwarz umrandet. Spalten a bis f, Zeilen 1 bis 6, a1 oben links.")
links, rechts = st.columns(2)
with links:
    st.markdown("**Suche mit Netz** (PUCT)")
    st.plotly_chart(figur_anteile(a["zuege"], a["netz"], C.COLOR_NETZ, a["netz_zug"]), width="stretch", key="bild_netz")
with rechts:
    st.markdown("**Suche ohne Netz** (UCT stark)")
    st.plotly_chart(figur_anteile(a["zuege"], a["uct"], C.COLOR_UCT, a["uct_zug"]), width="stretch", key="bild_uct")
art1, text1 = ev.verdict_stellung(a["netz_zug"], a["uct_zug"], float(a["netz"][a["netz_zug"]]), float(a["uct"][a["uct_zug"]]), a["wert"])
getattr(st, art1)(text1)
with st.expander("Und was sagt das Netz ganz ohne Suche?"):
    bester_prior = int(a["prior"].argmax())
    st.plotly_chart(figur_anteile(a["zuege"], a["prior"], C.COLOR_NETZ, bester_prior), width="stretch", key="bild_prior")
    st.caption(f"Nur die Zugbewertung des Netzes, ein einziger Aufruf. Bester Zug danach: {ev.feld_name(bester_prior)} ({komma(100 * a['prior'][bester_prior], 0)} %).")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Netz gegen Zufallsläufe")
st.caption("Regler: Simulationen, Trainingsstand, Gegner. 200 Partien je Punkt und Netz, vorgerechnet; beide Seiten bekommen gleich viele Simulationen. Gegen UCT stark steht zusätzlich der Wert bei etwa gleicher Rechenzeit da.")
zeitgleich = (D.faktor(sims2)["sims_uct"], D.zeitgleich_je_seed(marke, sims2)) if gegner == "stark" else None
art2, text2 = ev.verdict_budget(sims2, marke, C.GEGNER_NAMEN[gegner], D.punkte_je_seed(marke, sims2, gegner), zeitgleich=zeitgleich)
getattr(st, art2)(text2)
sims_alle = [s for s in C.SIMS_WERTE if D.hat_punkt(marke, s, gegner)]
art3, text3 = ev.verdict_verlauf(sims_alle, [D.punkte_je_seed(marke, s, gegner) for s in sims_alle])
getattr(st, art3)(text3)
st.markdown(f"**Über die Simulationen** (Stand {ganz(marke)} Partien; Linie: Mittel, Kreise: die beiden Netze)")
st.plotly_chart(figur_sims(marke, gegner), width="stretch", key="bild_sims")
st.markdown(f"**Über den Trainingsstand** ({ganz(sims2)} Simulationen, {C.GEGNER_NAMEN[gegner]})")
st.plotly_chart(figur_training(sims2, gegner), width="stretch", key="bild_training")

st.markdown("**Eine Partie zum Durchklicken** (Netz mit Zufalls-Seed 1, gleiche Eröffnung, einmal mit dem Netz als Rot, einmal als Blau; Regler unter den Brettern)")
beispiele = D.punkt(C.SEEDS[0], marke, sims2, gegner)["beispiele"]
p_links, p_rechts = st.columns(2)
for spalte, spiel, name in ((p_links, beispiele[0], "bild_partie_rot"), (p_rechts, beispiele[1], "bild_partie_blau")):
    with spalte:
        netz_farbe = "Rot" if spiel["netz_ist_rot"] else "Blau"
        sieger = "Rot" if spiel["sieger"] == 0 else "Blau"
        wer = "das Netz" if sieger == netz_farbe else "die Suche ohne Netz"
        st.markdown(f"Netz spielt **{netz_farbe}**; nach {len(spiel['zuege'])} Zügen gewinnt **{sieger}** ({wer}).")
        st.plotly_chart(figur_partie(spiel["zuege"], start=C.EROEFFNUNG_STEINE), width="stretch", key=name)
st.caption("Die ersten zwei Züge sind die Eröffnung aus Zufallssteinen. Die Zahlen auf den Steinen sind die Zugnummern.")

with st.expander("Alle Messwerte (Punkte des Netzes in Prozent, Zufalls-Seed 1 / 2)"):
    for g in C.GEGNER:
        st.markdown(f"**Gegen {C.GEGNER_NAMEN[g]}**")
        zeilen = []
        for m in C.MARKEN:
            z = {"Trainingsstand": ganz(m)}
            for s in C.SIMS_WERTE:
                z[f"{ganz(s)} Sim."] = paar(D.punkte_je_seed(m, s, g))
            z["ohne Suche (UCT " + ganz(C.SIMS_OHNE_SUCHE) + ")"] = paar([D.ohne_suche(seed, m, g)["punkte"] for seed in C.SEEDS])
            zeilen.append(z)
        st.table(zeilen)
    st.markdown("**Gegen UCT stark bei etwa gleicher Rechenzeit**")
    st.table([{"Trainingsstand": ganz(m), **{f"{ganz(s)} Sim. gegen {ganz(D.faktor(s)['sims_uct'])}": paar(D.zeitgleich_je_seed(m, s)) for s in C.SIMS_WERTE}} for m in C.MARKEN])
    groesste_se = max(z["se"] for name in ("partien", "ohne_suche", "zeitgleich") for z in D.abschnitt(name))
    st.caption(f"Standardfehler über die 100 Eröffnungen: höchstens {komma(groesste_se)} Punkte.")
with st.expander("Wie stark ist der Gegner selbst?"):
    st.table([{"Simulationen je Zug": ganz(z["sims"]), "Punkte UCT stark gegen UCT pur in %": komma(z["punkte_stark"]), "Standardfehler": komma(z["se"])} for z in D.abschnitt("kontrolle")["zeilen"]])
    st.caption(f"Die starke Fassung (RAVE, Brückenantwort, eigene Abstimmung) ist deutlich stärker. Abgestimmt wurde bei {ganz(C.ABSTIMM_SIMS)} Simulationen auf Eröffnungen, die nicht in der Messung vorkommen (Zufalls-Seed {C.SEED_ABSTIMMUNG}).")
with st.expander("Trainingsdauer und Rechenzeit je Zug"):
    st.table([{"Partien": ganz(m),
               "Minuten Seed 1 / 2": paar([D.training(s, m)["minuten"] for s in C.SEEDS]),
               "Stellungen Seed 1 / 2": " / ".join(ganz(D.training(s, m)["positionen"]) for s in C.SEEDS)} for m in C.MARKEN])
    st.table([{"Simulationen": ganz(s), "Netz: Sekunden je Zug (Median)": komma(D.zeit("netz", s)["median_s"], 3),
               "UCT stark": komma(D.zeit("uct_stark", s)["median_s"], 3), "UCT pur": komma(D.zeit("uct_pur", s)["median_s"], 3)} for s in C.SIMS_WERTE])
    st.markdown("**Etwa gleiche Rechenzeit je Zug** (gemessen abwechselnd auf denselben Stellungen)")
    st.table([{"Simulationen des Netzes": ganz(s), "Netz: Sekunden je Zug": komma(D.faktor(s)["netz_s"], 3), "Durchläufe ohne Netz": ganz(D.faktor(s)["sims_uct"]),
               "ohne Netz: Sekunden je Zug": komma(D.faktor(s)["uct_s"], 3), "Faktor": komma(D.faktor(s)["sims_uct"] / s, 1)} for s in C.SIMS_WERTE])
    st.caption("Training auf einer GTX 1650, Züge auf einem Prozessorkern desselben Rechners (Netz in numpy, UCT in reinem Python; die Zeiten hängen von dieser Umsetzung ab). Die beiden Zeittabellen stammen aus getrennten "
               "Messungen. Auf anderen Rechnern und in der Cloud sind die Zeiten anders.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
faktoren = [D.faktor(s)["sims_uct"] / s for s in C.SIMS_WERTE]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Brett 6×6** | Alle Zahlen gelten für dieses Brett. Über größere Bretter ist nichts gemessen. |
| **Kleines Netz** (7 Schichten, 48 Kanäle) | Das ist eine verkleinerte Nachbildung des Verfahrens, kein AlphaZero in voller Größe. |
| **Gleiche Zahl oder gleiche Zeit** | Eine Simulation mit Netz kostet hier etwa so viel wie {komma(min(faktoren), 0)} bis {komma(max(faktoren), 0)} Durchläufe ohne Netz. Beide Vergleiche stehen oben; der Faktor gilt für diese Python-Umsetzung und diesen Rechner. |
| **Gegner** | UCT mit RAVE und Brückenantwort, abgestimmt bei {ganz(C.ABSTIMM_SIMS)} Simulationen. Außer der Brückenantwort im Zufallslauf kennt er keine virtuellen Verbindungen. Stärkere klassische Hex-Programme sind nicht geprüft. |
| **Kein Löser** | Über fehlerfreies Spiel sagt die Demo nichts; auch nicht, ob das Netz „richtig“ zieht. |
| **Zwei Zufalls-Seeds** | Je Verfahren zwei Netze; die Streuung zwischen Trainingsläufen ist damit nur grob bekannt. |
| **Eröffnungen aus Zufallssteinen** | Gemessen wird nach 2 zufälligen Steinen. Partien vom leeren Brett sind nicht gemessen. |
| **Training** | Die Rechnung auf der Grafikkarte ist in PyTorch nicht garantiert bitgleich wiederholbar. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleiche-zeit-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Brett mit den Regeln von Hex und eine Stellung, gesucht ist ein Zug. Beide Suchen bauen einen Baum, in dem jede Kante aus Stellung $s$ und Zug $a$ ihre Besuche $N(s,a)$ und ein mittleres Ergebnis $Q(s,a)$ trägt.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$ | Stellung und Zug |
| $N(s,a)$ | Zahl der Besuche der Kante |
| $Q(s,a)$ | mittleres Ergebnis aus Sicht des Ziehenden: mit Netz von −1 bis +1, ohne Netz als Gewinnanteil von 0 bis 1 |
| $P(s,a)$ | Zugbewertung des Netzes (Wahrscheinlichkeit über die freien Felder) |
| $v(s)$ | Bewertung des Netzes für die Stellung |
| $c$ | Gewicht der Erkundung |
| $z$ | Ausgang der Partie aus Sicht des Ziehenden, $+1$ oder $-1$ |
| $\pi$ | Besuchsanteile der Suche an der Wurzel |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/gleiche-zeit-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    cfg = D.abschnitt("abstimmung")["stark"]
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Brett und die Regeln. Gesucht: ein Zug. Beide Suchen bauen einen Baum, in dem jede Kante (Stellung $s$, Zug $a$) Besuche $N(s,a)$ und ein mittleres Ergebnis $Q(s,a)$ trägt.

| Symbol | Bedeutung |
|---|---|
| $s, a$ | Stellung und Zug |
| $N(s,a)$ | Zahl der Besuche der Kante |
| $Q(s,a)$ | mittleres Ergebnis (−1 bis +1 aus Sicht des Ziehenden) |
| $P(s,a)$ | Zugbewertung des Netzes (Wahrscheinlichkeit über die freien Felder) |
| $v(s)$ | Bewertung des Netzes für die Stellung |
| $c$ | Gewicht der Erkundung |
| $z$ | Ausgang der Partie aus Sicht des Ziehenden, $+1$ oder $-1$ |
| $\pi$ | Besuchsanteile der Suche an der Wurzel |

**Suche mit Netz (PUCT).** An jedem Knoten wird der Zug mit dem größten Wert gewählt:
$$a^* = \arg\max_a \Big( Q(s,a) + c\, P(s,a)\, \frac{\sqrt{\sum_b N(s,b) + 1}}{1 + N(s,a)} \Big), \qquad c = 1{,}5.$$
Ein noch nie besuchter Zug startet mit $Q = v(s) - 0{,}2$. Am Ende eines Durchlaufs wandert $v$ (oder der Ausgang, falls die Partie zu Ende ist) mit wechselndem Vorzeichen den Pfad hinauf.
Gezogen wird der meistbesuchte Zug.
""" + rf"""
**Suche ohne Netz (UCT stark).** Je Zug die Besuche $N$ und der Gewinnanteil $q$ (0 bis 1), dazu die Zahl $n_R$ und der Gewinnanteil $q_R$ aller Durchläufe, in denen derselbe Spieler das Feld später
belegt hat (RAVE). Gewählt wird nach
$$(1-\beta)\, q + \beta\, q_R + c_u \sqrt{{\tfrac{{\ln n}}{{N+1}}}}, \qquad \beta = \frac{{n_R}}{{n_R + N + 4 b^2 N n_R}},$$
mit abgestimmtem $b = {komma(cfg['rave'], 4).rstrip('0')}$ und $c_u = {komma(cfg['c'], 2)}$. Züge ohne jede Statistik kommen zuerst; Gleichstände entscheidet die zufällige Reihenfolge der Züge im Knoten.
Im Baum wird ein sofortiger Gewinnzug genommen, in den Zufallsläufen wird nicht danach gesucht. Ein neuer Knoten entsteht erst, wenn die Kante schon {cfg['ausbau']}-mal besucht war. Im Zufallslauf wird eine angegriffene **Brücke** (zwei Steine mit zwei
gemeinsamen freien Feldern) sofort beantwortet.
""" + r"""
**Netz und Lernen.** Die Eingabe sind sieben Ebenen über dem Brett (eigene Steine, gegnerische, leer, vier Ränder), aus Sicht des Spielers am Zug, der immer oben und unten verbindet. Sieben Faltungsschichten über
die sechs Nachbarfelder, dann zwei Köpfe. Minimiert wird
$$\ell = (z - v)^2 - \pi^\top \log p$$
mit $p = P(s,\cdot)$, dazu eine Gewichtsbestrafung im Optimierer (AdamW). Trainingsdaten sind nur Partien gegen sich selbst; die 180-Grad-Drehung des Bretts dient als Datenvermehrung.

**Literatur.** D. Silver u. a.: *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017, arXiv 1712.01815 (in Teilen gelesen; dort ohne Datenvermehrung durch Drehung).
T. Anthony, Z. Tian, D. Barber: *Thinking Fast and Slow with Deep Learning and Tree Search*, 2017, arXiv 1705.08439 (in Teilen gelesen; untersucht diese Kreislaufidee an Hex).
"""
    )

with pdf_bereich:
    zeilen_pdf = [("Trainingsstand", f"{ganz(marke)} Partien"), ("Simulationen je Zug (Experiment 2)", ganz(sims2)), ("Gegner", C.GEGNER_NAMEN[gegner]),
                  ("Punkte des Netzes, Seeds 1 / 2", f"{paar(D.punkte_je_seed(marke, sims2, gegner))} %"),
                  ("Stellung (Experiment 1)", f"Partie {partie + 1}, {a['k']} Züge, {ganz(sims)} Simulationen")]
    stand = (partie, zug, sims, sims2, marke, gegner)
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("AlphaZero an Hex: Was bringt ein Netz der Suche?", zeilen_pdf, [kern_text, zeit_text, text1, text2, text3]), stand)
    if st.session_state.get("pdf", (None, None))[1] == stand:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="alphazero-hex.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
