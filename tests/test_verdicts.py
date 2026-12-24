"""Verdikte an von Hand gesetzten Werten: jeder Zweig, jede Schwelle und jede Zahl im Text."""

import pytest

import azh_evaluation as ev


def test_feld_name():
    assert ev.feld_name(0) == "a1" and ev.feld_name(5) == "f1" and ev.feld_name(6) == "a2" and ev.feld_name(35) == "f6"


@pytest.mark.parametrize("wert,lage", [(0.8, "klar im Vorteil"), (0.5, "leicht im Vorteil"), (0.11, "leicht im Vorteil"), (0.1, "ausgeglichen"), (-0.1, "ausgeglichen"),
                                       (-0.3, "leicht im Nachteil"), (-0.51, "klar im Nachteil")])
def test_verdict_stellung_beschreibt_die_bewertung(wert, lage):
    art, text = ev.verdict_stellung(7, 7, 0.6, 0.4, wert)
    assert art == "info" and f"**{lage}**" in text and f"{wert:.2f}".replace(".", ",") in text


def test_verdict_stellung_gleicher_zug():
    _, text = ev.verdict_stellung(7, 7, 0.62, 0.4, 0.0)
    assert "Beide Suchen wählen **b2**" in text and "62 %" in text and "40 %" in text


def test_verdict_stellung_verschiedene_zuege():
    _, text = ev.verdict_stellung(7, 14, 0.62, 0.45, 0.0)
    assert "uneins" in text and "**b2**" in text and "**c3**" in text and "45 %" in text and "Experiment 2" in text


@pytest.mark.parametrize("punkte,art", [([94.5, 95.0], "success"), ([50.5, 51.0], "success"), ([40.0, 49.5], "warning"), ([50.0, 60.0], "info"), ([45.0, 55.0], "info")])
def test_verdict_budget_art(punkte, art):
    a, text = ev.verdict_budget(128, 30000, "UCT stark", punkte)
    assert a == art and "**128**" in text and "30\u00a0000" in text and "UCT stark" in text
    assert " / ".join(f"{p:.1f}".replace(".", ",") for p in punkte) in text


def test_verdict_verlauf_faellt_in_jedem_schritt():
    art, text = ev.verdict_verlauf([32, 128, 512], [[95.0, 94.0], [80.0, 81.0], [70.0, 69.0]])
    assert art == "info" and "in jedem Schritt **weniger**" in text and "95,0 / 94,0" in text and "512: 70,0 / 69,0" in text


def test_verdict_verlauf_faellt_nicht_in_jedem_schritt():
    _, text = ev.verdict_verlauf([32, 128, 512], [[95.0, 94.0], [60.0, 61.0], [70.0, 69.0]])
    assert "nicht bei beiden Netzen in jedem Schritt" in text and "**weniger**" not in text


def test_verdict_verlauf_waechst_und_bleibt():
    assert "wächst" in ev.verdict_verlauf([32, 512], [[60.0, 60.0], [90.0, 90.0]])[1]
    assert "kaum" in ev.verdict_verlauf([32, 512], [[60.0, 60.0], [61.0, 60.0]])[1]


def test_verdict_kern_nennt_alle_zahlen():
    art, text = ev.verdict_kern([94.0, 95.0], [70.0, 71.0], 32, 512, [56.0, 57.0], 1000)
    assert art == "success"
    for teil in ("94,0 / 95,0 %", "(32 Simulationen)", "70,0 / 71,0 %", "(512 Simulationen)", "1\u00a0000 Simulationen", "56,0 / 57,0 %"):
        assert teil in text, teil
    assert ev.verdict_kern([94.0, 95.0], [49.0, 71.0], 32, 512, [56.0, 57.0], 1000)[0] == "info"


def test_hand_beispiel_rechnet_wie_die_formel():
    h = ev.hand_beispiel()
    b = {z["zug"]: z for z in h["zeilen"]}
    assert b["A"]["u"] == pytest.approx(1.5 * 0.5 * 21 ** 0.5 / 15)
    assert b["B"]["u"] == pytest.approx(1.5 * 0.3 * 21 ** 0.5 / 6)
    assert b["C"]["u"] == pytest.approx(1.5 * 0.2 * 21 ** 0.5 / 2)
    assert h["beste"] == "C" and h["beste_q"] == "B"           # Q + U: A 0,329, B 0,594, C 0,637


def test_verdict_verlauf_in_jedem_schritt_gilt_je_netz():
    """Die Bänder der Simulationszahlen dürfen sich überlappen: entscheidend ist, dass jedes Netz für sich in jedem Schritt verliert."""
    _, text = ev.verdict_verlauf([32, 128, 512], [[100.0, 99.5], [98.5, 97.0], [97.0, 96.5]])
    assert "in jedem Schritt" in text and "nicht bei beiden" not in text
    _, text = ev.verdict_verlauf([32, 128, 512], [[100.0, 90.0], [90.0, 92.0], [80.0, 80.0]])
    assert "nicht bei beiden Netzen in jedem Schritt" in text


def test_verdict_budget_nennt_den_wert_bei_gleicher_zeit():
    _, text = ev.verdict_budget(128, 30000, "UCT stark", [80.0, 70.0], zeitgleich=(2100, [40.0, 30.5]))
    assert "2\u00a0100" in text and "40,0 / 30,5" in text and "gleicher Rechenzeit" in text
    assert "gleicher Rechenzeit" not in ev.verdict_budget(128, 30000, "UCT pur", [80.0, 70.0])[1]


@pytest.mark.parametrize("punkte,art,wort", [([[60.0, 55.0], [70.0, 51.0]], "success", "liegt das Netz in diesen Messungen vorn"),
                                             ([[40.0, 45.0], [30.0, 49.0]], "warning", "ist hier die Suche ohne Netz stärker"),
                                             ([[60.0, 55.0], [30.0, 49.0]], "info", "hängt hier vom Budget oder vom Netz ab")])
def test_verdict_zeit(punkte, art, wort):
    a, text = ev.verdict_zeit([(32, 190, punkte[0]), (512, 3000, punkte[1])])
    assert a == art and wort in text and "190" in text and "3\u00a0000" in text


@pytest.mark.parametrize("zeit,art,wort", [([60.0, 55.0], "success", "gleicher Rechenzeit"), ([34.0, 32.0], "warning", "die Suche ohne Netz vorn"),
                                           ([49.5, 55.0], "info", "nicht bei beiden Netzen")])
def test_verdict_budget_farbe_beachtet_die_gleiche_zeit(zeit, art, wort):
    a, text = ev.verdict_budget(128, 2500, "UCT stark", [62.5, 58.0], zeitgleich=(630, zeit))
    assert a == art and wort in text

