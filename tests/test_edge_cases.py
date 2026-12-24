"""Randfälle: winzige Bretter, ein freies Feld, eine Simulation, Zug-Regler jenseits des Partieendes."""

import numpy as np
import pytest

import azh_brett
import azh_constants as C
import azh_evaluation as ev
import azh_suche
import azh_uct


def test_brett_mit_einem_feld():
    bi = azh_brett.BrettInt(1)
    assert bi.verbindet_ou(1) and bi.verbindet_lr(1) and not bi.verbindet_ou(0)
    assert bi.gewinnfelder(0, 1, 0) == 1


def test_brett_zwei_mal_zwei():
    bi = azh_brett.BrettInt(2)
    assert bi.verbindet_ou(0b0101) and bi.verbindet_ou(0b0110) and not bi.verbindet_ou(0b0011) and bi.verbindet_lr(0b0011)


def test_uct_mit_nur_einem_freien_feld_und_einem_durchlauf():
    u = azh_uct.Uct(3)
    rot, blau = 0b001_101_100, 0b110_010_010     # nur Feld 0 frei, noch niemand verbunden
    assert u.zug(rot, blau, 0, 1, 1, 1) == 0
    assert u.zug(0, 0, 0, 1, 1, 1) in range(9)


def test_suche_mit_einer_simulation():
    br = azh_brett.Brett(3)
    me = op = np.zeros(1, np.uint64)
    N, W, V = azh_suche.Suche(br).lauf(me, op, 1, lambda m, o: (np.zeros((len(m), 9), np.float32), np.zeros(len(m), np.float32)))
    assert N.sum() == 1


@pytest.mark.parametrize("partie", range(C.E1_PARTIEN))
def test_zug_regler_wird_auf_die_letzte_stellung_vor_dem_ende_begrenzt(partie):
    voll = ev.beispiel_partie(partie)["zuege"]
    z, k = ev.stellung(partie, 99)
    assert k == len(voll) - 1 and z == voll[:-1]
    z, k = ev.stellung(partie, 0)
    assert z == [] and k == 0


@pytest.mark.parametrize("zug", [0, C.ZUG_MAX])
def test_stellungsanalyse_am_anfang_und_ganz_hinten(zug):
    a = ev.analyse_stellung(0, zug, C.E1_SIMS[0])
    assert a["netz"].sum() == pytest.approx(1.0) and a["uct"].sum() == pytest.approx(1.0) and a["prior"].sum() == pytest.approx(1.0)
    belegt = set(a["zuege"])
    assert a["netz_zug"] not in belegt and a["uct_zug"] not in belegt
    assert all(a["netz"][x] == 0 and a["uct"][x] == 0 and a["prior"][x] == 0 for x in belegt)
    assert -1 <= a["wert"] <= 1
