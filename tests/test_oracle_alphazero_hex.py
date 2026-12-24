"""Orakel: (1) exakter Löser durch Ausprobieren auf kleinen Brettern gegen beide Suchen, (2) schlichte Objekt-Fassung der PUCT-Suche gegen die vektorisierte,
(3) Vorwärtsrechnung des Netzes Feld für Feld gegen die numpy-Fassung."""

import math
from functools import lru_cache

import numpy as np
import pytest

import azh_brett
import azh_daten
import azh_netz
import azh_rng
import azh_suche
import azh_uct
from conftest import verbindet_langsam


def loeser(n):
    """gewinnt(rot, blau, farbe): kann der Spieler am Zug bei bestem Spiel gewinnen? (Minimax mit Zwischenspeicher)"""
    br = azh_brett.BrettInt(n)

    @lru_cache(maxsize=None)
    def gewinnt(rot, blau, farbe):
        leer = br.FULL & ~(rot | blau)
        m = leer
        while m:
            x = m & -m
            m ^= x
            r2, b2 = (rot | x, blau) if farbe == 0 else (rot, blau | x)
            if (br.verbindet_ou(r2) if farbe == 0 else br.verbindet_lr(b2)) or not gewinnt(r2, b2, 1 - farbe):
                return True
        return False

    def gute_zuege(rot, blau, farbe):
        aus = []
        for x in range(n * n):
            if (rot | blau) >> x & 1:
                continue
            r2, b2 = (rot | 1 << x, blau) if farbe == 0 else (rot, blau | 1 << x)
            if (br.verbindet_ou(r2) if farbe == 0 else br.verbindet_lr(b2)) or not gewinnt(r2, b2, 1 - farbe):
                aus.append(x)
        return aus

    return br, gewinnt, gute_zuege


def stellungen(n, anzahl, steine, seed):
    br = azh_brett.Brett(n)
    return azh_brett.eroeffnungen(br, anzahl, steine, seed, azh_rng.STROM_EROEFFNUNG_PRUEFUNG)


@pytest.mark.parametrize("n", [3, 4])
def test_der_erste_spieler_gewinnt_das_leere_brett(n):
    _, gewinnt, _ = loeser(n)
    assert gewinnt(0, 0, 0)


@pytest.mark.parametrize("n,steine", [(3, 2), (4, 5)])
def test_uct_findet_gewinnzuege_auf_kleinen_brettern(n, steine):
    _, gewinnt, gute = loeser(n)
    br = azh_brett.BrettInt(n)
    # geprüft wird die Einstellung, mit der die Messungen laufen; mit c = 0 ohne Abstimmung hat die Suche keine Konvergenzgarantie
    u = azh_uct.Uct(n, **azh_daten.abschnitt("abstimmung")["stark"])
    geprueft = 0
    for i, z in enumerate(stellungen(n, 25, steine, 40 + n)):
        rot, blau, farbe = azh_uct.absolute_steine(br, z)
        if br.verbindet_ou(rot) or br.verbindet_lr(blau) or not gewinnt(rot, blau, farbe):
            continue
        geprueft += 1
        for seed in (8, 9, 10):
            assert u.zug(rot, blau, farbe, 3000, seed, i) in gute(rot, blau, farbe), (z, seed)
    assert geprueft >= 8


def gleichverteilt(me, op):
    """Ersatznetz ohne Wissen: alle Züge gleich, Bewertung 0."""
    return np.zeros((len(me), 9), np.float32), np.zeros(len(me), np.float32)


def test_puct_findet_gewinnzuege_auf_3x3_ohne_netzwissen():
    n = 3
    _, gewinnt, gute = loeser(n)
    br = azh_brett.Brett(n)
    bi = azh_brett.BrettInt(n)
    geprueft = 0
    for z in stellungen(n, 25, 2, 43):
        rot, blau, farbe = azh_uct.absolute_steine(bi, z)
        if bi.verbindet_ou(rot) or bi.verbindet_lr(blau) or not gewinnt(rot, blau, farbe):
            continue
        geprueft += 1
        me, op = br.stellungen([z])
        N, W, _ = azh_suche.Suche(br).lauf(me, op, 3000, gleichverteilt)
        zug = br.absolut(int(azh_suche.bester_zug(N, W)[0]), len(z))
        assert zug in gute(rot, blau, farbe), z
    assert geprueft >= 8


# ----- schlichte PUCT-Fassung -----

class _Knoten:
    pass


def puct_schlicht(br, me, op, sims, bewerte, c=1.5, fpu=0.2):
    def neu(me, op, ende):
        k = _Knoten()
        k.me, k.op, k.ende = me, op, ende
        if ende:
            k.v = -1.0
            return k
        a_me, a_op = np.array([me], np.uint64), np.array([op], np.uint64)
        k.frei = br.frei(a_me, a_op)[0]
        logit, v = bewerte(a_me, a_op)
        k.P = azh_suche.softmax_maske(logit, k.frei[None])[0]
        k.v = float(v[0])
        k.N, k.W, k.kind = np.zeros(br.N), np.zeros(br.N), {}
        return k

    wurzel = neu(me, op, False)
    for _ in range(sims):
        k, pfad = wurzel, []
        while True:
            q = np.where(k.N > 0, k.W / np.maximum(k.N, 1), k.v - fpu)
            wert = q + c * k.P * math.sqrt(k.N.sum() + 1) / (1 + k.N)
            wert[~k.frei] = -1e18
            a = int(wert.argmax())
            pfad.append((k, a))
            ch = k.kind.get(a)
            if ch is None:
                m2, o2, sieg = br.zug(np.array([k.me], np.uint64), np.array([k.op], np.uint64), np.array([a]))
                ch = k.kind[a] = neu(int(m2[0]), int(o2[0]), bool(sieg[0]))
                break
            if ch.ende:
                break
            k = ch
        v = ch.v
        for k, a in reversed(pfad):
            v = -v
            k.W[a] += v
            k.N[a] += 1
    return wurzel.N


def pseudonetz(n):
    """Deterministische, unterschiedliche Bewertungen aus den Brettern (kein Netz nötig)."""
    def f(me, op):
        with np.errstate(over="ignore"):
            mix = (me * np.uint64(0x9E3779B97F4A7C15)) ^ (op * np.uint64(0xBF58476D1CE4E5B9))
            x = (mix[:, None] + np.arange(n * n, dtype=np.uint64)[None, :] * np.uint64(0x94D049BB133111EB)) >> np.uint64(40)
        u = x.astype(np.float64) / float(1 << 24)
        return (3 * u).astype(np.float32), (2 * u[:, 0] - 1).astype(np.float32)
    return f


@pytest.mark.parametrize("sims", [1, 17, 120])
def test_vektorisierte_puct_gleich_der_schlichten(sims):
    n = 4
    br = azh_brett.Brett(n)
    pos = stellungen(n, 12, 3, 45) + stellungen(n, 6, 9, 46)
    pos = [z for z in pos if not _beendet(n, z)]
    me, op = br.stellungen(pos)
    N, _, _ = azh_suche.Suche(br).lauf(me, op, sims, pseudonetz(n))
    for i in range(len(pos)):
        assert np.array_equal(N[i], puct_schlicht(br, int(me[i]), int(op[i]), sims, pseudonetz(n)))
    assert (N.sum(1) == sims).all()


def _beendet(n, zuege):
    bi = azh_brett.BrettInt(n)
    rot, blau, _ = azh_uct.absolute_steine(bi, zuege)
    return bi.verbindet_ou(rot) or bi.verbindet_lr(blau)


# ----- Netz Feld für Feld -----

def netz_schlicht(d, me, op):
    n, C, L = (int(x) for x in d["meta"])
    N = n * n
    zellen = [divmod(i, n) for i in range(N)]
    x = np.zeros((7, n, n))
    for i, (r, c) in enumerate(zellen):
        m, o = me >> i & 1, op >> i & 1
        x[:3, r, c] = m, o, 1 - m - o
        x[3, r, c], x[4, r, c], x[5, r, c], x[6, r, c] = r == 0, r == n - 1, c == 0, c == n - 1
    for l in range(L):
        W, b = d[f"conv{l}.weight"].astype(float), d[f"conv{l}.bias"].astype(float)
        z = np.zeros((C, n, n))
        for r in range(n):
            for c in range(n):
                summe = b.copy()
                for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0)):
                    if 0 <= r + dr < n and 0 <= c + dc < n:
                        summe += W[:, :, 1 + dr, 1 + dc] @ x[:, r + dr, c + dc]
                z[:, r, c] = np.maximum(summe, 0)
        x = x + z if l else z
    logit = np.tensordot(d["pol.weight"].astype(float)[0, :, 0, 0], x, axes=1).ravel() + float(d["pol.bias"][0])
    lecke = lambda a: np.where(a > 0, a, 0.1 * a)
    v = lecke(np.tensordot(d["val.weight"].astype(float)[:, :, 0, 0], x, axes=1) + d["val.bias"].astype(float)[:, None, None]).ravel()
    h = lecke(d["f1.weight"].astype(float) @ v + d["f1.bias"])
    return logit, math.tanh(float((d["f2.weight"].astype(float) @ h + d["f2.bias"])[0]))


def test_netz_gegen_die_schlichte_faltung():
    import azh_constants as C
    import azh_daten as D
    pfad = D.gewichte(C.SEEDS[0], C.MARKEN[-1])
    d = azh_netz.lade(pfad)
    netz = azh_netz.Netz(pfad)
    br = azh_brett.Brett(C.N_BRETT)
    me, op = br.stellungen(stellungen(C.N_BRETT, 3, 7, 47))
    logit, v = netz(me, op)
    for i in range(3):
        l2, v2 = netz_schlicht(d, int(me[i]), int(op[i]))
        assert logit[i] == pytest.approx(l2, abs=2e-3)
        assert float(v[i]) == pytest.approx(v2, abs=2e-3)


def test_stapelweise_gleich_einzeln():
    import azh_constants as C
    import azh_daten as D
    netz = azh_netz.Netz(D.gewichte(C.SEEDS[0], C.MARKEN[0]))
    br = azh_brett.Brett(C.N_BRETT)
    me, op = br.stellungen(stellungen(C.N_BRETT, 9, 6, 48))
    a, b = azh_netz.Stapelweise(netz, 4)(me, op), netz(me, op)
    assert a[0] == pytest.approx(b[0], abs=1e-4) and a[1] == pytest.approx(b[1], abs=1e-4)


def test_verbindet_langsam_an_handbeispiel():
    assert verbindet_langsam({(0, 1), (1, 0), (2, 0)}, 3) and not verbindet_langsam({(0, 0), (1, 1), (2, 2)}, 3)
