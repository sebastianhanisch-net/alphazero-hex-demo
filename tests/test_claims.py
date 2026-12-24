"""Jede Zahl in README und App: aus azh_daten.json bzw. den Konstanten nachgerechnet, mit den erwarteten Werten fest im Test.
Nach einer neuen Messung schlägt dieser Test an, bis README und Test nachgezogen sind."""

import re
from pathlib import Path

import pytest

import azh_constants as C
import azh_daten as D
import azh_netz
import azh_suche

ORDNER = Path(__file__).resolve().parent.parent
README = (ORDNER / "README.md").read_text(encoding="utf-8").replace("\u00a0", " ")
APP = (ORDNER / "app.py").read_text(encoding="utf-8")

STARK = {2500: ("82,5 / 73,0", "62,5 / 58,0", "45,0 / 40,5"), 5000: ("91,0 / 92,5", "74,5 / 75,5", "59,0 / 57,0"), 10000: ("96,5 / 94,5", "83,5 / 80,0", "69,0 / 68,0"),
         20000: ("96,0 / 96,0", "84,0 / 84,5", "73,5 / 75,5"), 30000: ("96,0 / 96,0", "81,5 / 83,0", "73,5 / 75,0")}
PUR = {2500: ("99,5 / 100,0", "99,0 / 98,5", "96,5 / 92,5"), 5000: ("100,0 / 100,0", "100,0 / 99,5", "99,0 / 99,5"), 10000: ("99,5 / 100,0", "100,0 / 100,0", "99,0 / 98,5"),
       20000: ("100,0 / 100,0", "100,0 / 100,0", "99,0 / 98,5"), 30000: ("100,0 / 100,0", "100,0 / 100,0", "99,5 / 100,0")}
# Gegen UCT stark bei etwa gleicher Rechenzeit (32, 128, 512 Simulationen des Netzes)
ZEIT = {2500: ("40,0 / 44,5", "34,0 / 32,0", "28,5 / 27,5"), 5000: ("68,5 / 62,0", "49,5 / 48,0", "46,5 / 43,0"), 10000: ("76,0 / 77,5", "65,5 / 65,0", "61,0 / 58,0"),
        20000: ("82,0 / 79,5", "71,0 / 70,0", "64,5 / 64,5"), 30000: ("80,5 / 79,5", "72,5 / 71,5", "66,0 / 67,0")}


def _zeile(marke, werte):
    return "| " + " | ".join([D.ganz(marke).replace("\u00a0", " "), *werte]) + " |"


@pytest.mark.parametrize("marke", C.MARKEN)
@pytest.mark.parametrize("gegner,soll", [("stark", STARK), ("pur", PUR)])
def test_messtabellen(marke, gegner, soll):
    ist = tuple(D.paar(D.punkte_je_seed(marke, s, gegner)) for s in C.SIMS_WERTE)
    assert ist == soll[marke]
    assert _zeile(marke, soll[marke]) in README


def test_kernsatz_nennt_die_werte_des_fertigen_netzes():
    assert STARK[C.MARKEN[-1]][0] in README and STARK[C.MARKEN[-1]][2] in README
    assert "96,0 / 96,0 %" in README and "73,5 / 75,0 %" in README and "45,0 / 40,5 %" in README
    for marke in C.MARKEN:
        klein, mittel, gross = (D.punkte_je_seed(marke, s, "stark") for s in C.SIMS_WERTE)
        assert all(a > b > c for a, b, c in zip(klein, mittel, gross)), marke     # "von 32 über 128 zu 512 kleiner" an jedem Stand, je Netz


def test_ohne_suche():
    stark = [D.ohne_suche(s, C.MARKEN[-1], "stark")["punkte"] for s in C.SEEDS]
    pur = [D.ohne_suche(s, C.MARKEN[-1], "pur")["punkte"] for s in C.SEEDS]
    assert D.paar(stark) == "59,5 / 57,0" and D.paar(pur) == "97,0 / 94,0"
    assert "59,5 / 57,0 %" in README and "97,0 / 94,0 %" in README and "1 000 Simulationen" in README
    assert C.SIMS_OHNE_SUCHE == 1000


def test_kontrolle_der_gegner():
    z = D.abschnitt("kontrolle")["zeilen"]
    assert [(x["sims"], x["punkte_stark"]) for x in z] == [(128, 97.5), (512, 97.0)]
    assert "bei 128 Simulationen 97,5 % und bei 512 Simulationen 97,0 %" in README


def test_abstimmung():
    a = D.abschnitt("abstimmung")
    assert a["stark"] == {"c": 0.03, "rave": 0.05, "bruecke": True, "ausbau": 4}
    assert a["pur"] == {"c": 0.5, "rave": -1.0, "bruecke": False, "ausbau": 1}
    assert "c = 0,03, RAVE b = 0,05, neuer Knoten ab 4 Besuchen" in README and "c = 0,5" in README
    assert a["sims"] == C.ABSTIMM_SIMS == 512


def test_standardfehler_und_messaufbau():
    hoechst = max(z["se"] for name in ("partien", "zeitgleich") for z in D.abschnitt(name))
    ohne = max(z["se"] for z in D.abschnitt("ohne_suche"))
    assert f"höchstens {D.komma(hoechst)} Punkte mit Suche und {D.komma(ohne)} Punkte ohne Suche" in README
    assert C.MESS_EROEFFNUNGEN == 100 and C.EROEFFNUNG_STEINE == 2 and all(z["partien"] == 200 for name in ("partien", "zeitgleich", "ohne_suche") for z in D.abschnitt(name))
    assert C.SEED_MESSUNG == 1000 and C.SEED_ABSTIMMUNG == 500


def test_training_dauer_und_netzgroesse():
    minuten = [D.training(s, C.MARKEN[-1])["minuten"] for s in C.SEEDS]
    assert D.paar(minuten) == "14,9 / 23,0" and "14,9 / 23,0 Minuten" in README
    netz = azh_netz.Netz(D.gewichte(1, C.MARKEN[-1]))
    assert (netz.L, netz.C) == (7, 48)
    assert "7 Faltungsschichten mit 48 Kanälen" in README and "Sieben Faltungsschichten" in APP
    assert azh_suche.C_PUCT == 1.5 and azh_suche.FPU == 0.2
    assert "c = 1,5" in README and "c = 1{,}5" in APP and "v(s) - 0{,}2" in APP and "minus 0,2" in README


def test_rechenzeiten_in_der_readme():
    netz = D.zeit("netz", 512)["median_s"]
    stark = D.zeit("uct_stark", 512)["median_s"]
    pur = D.zeit("uct_pur", 512)["median_s"]
    assert f"Netz {D.komma(netz, 2)} s, UCT stark {D.komma(stark, 2)} s, UCT pur {D.komma(pur, 2)} s" in README


def test_keine_verbotenen_saetze():
    for text in (README, APP):
        assert not re.search(r"AlphaZero nachgebaut", text)
        assert "fehlerfrei" not in text or "Über fehlerfreies Spiel sagt die Demo nichts" in text
    assert "schlägt die Baumsuche" not in README


@pytest.mark.parametrize("marke", C.MARKEN)
def test_tabelle_bei_gleicher_zeit(marke):
    ist = tuple(D.paar(D.zeitgleich_je_seed(marke, s)) for s in C.SIMS_WERTE)
    assert ist == ZEIT[marke]
    assert _zeile(marke, ist) in README


def test_gleiche_zeit_faktoren_und_fazit():
    assert [(D.faktor(s)["sims"], D.faktor(s)["sims_uct"]) for s in C.SIMS_WERTE] == [(32, 190), (128, 630), (512, 2100)]
    for s in C.SIMS_WERTE:
        f = D.faktor(s)
        assert 0.8 < f["uct_s"] / f["netz_s"] < 1.25          # "etwa gleiche Zeit"
        assert all(D.zeitgleich(seed, m, s)["sims_uct"] == f["sims_uct"] for seed in C.SEEDS for m in C.MARKEN)
        assert all(z < g for m in C.MARKEN for z, g in zip(D.zeitgleich_je_seed(m, s), D.punkte_je_seed(m, s, "stark")))     # an jedem Stand kleiner
        assert min(D.zeitgleich_je_seed(C.MARKEN[-1], s)) > 50 and max(D.zeitgleich_je_seed(C.MARKEN[0], s)) < 50
    assert max(D.zeitgleich_je_seed(5000, 128) + D.zeitgleich_je_seed(5000, 512)) < 50
    assert "190 / 630 / 2 100 Durchläufe" in README
    assert f"mit 32 Simulationen {ZEIT[30000][0]} %, mit 128 Simulationen {ZEIT[30000][1]} % und mit 512 Simulationen {ZEIT[30000][2]} %" in README
    assert f"({ZEIT[2500][0]}, {ZEIT[2500][1]} und {ZEIT[2500][2]} %)" in README and f"({ZEIT[5000][1]} und {ZEIT[5000][2]} %)" in README
    assert "ev.verdict_zeit" in APP
