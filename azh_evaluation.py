"""Auswertung: die live gerechnete Stellungsanalyse (Experiment 1) und die Verdikte als reine Funktionen (Art, Text)."""

from functools import lru_cache

import numpy as np

import azh_brett
import azh_constants as C
import azh_daten as D
import azh_netz
import azh_suche
import azh_uct
from azh_daten import ganz, komma, paar


@lru_cache(maxsize=1)
def brett():
    return azh_brett.Brett(C.N_BRETT)


@lru_cache(maxsize=16)
def netz(seed: int, marke: int):
    return azh_netz.Netz(D.gewichte(seed, marke))


def uct(gegner: str):
    return azh_uct.Uct(C.N_BRETT, **D.abschnitt("abstimmung")[gegner])


def beispiel_partie(partie: int) -> dict:
    """Gespeicherte Partie (Netz Seed 1, fertiger Stand, 128 Simulationen, Gegner UCT stark) als Quelle der Stellungen in Experiment 1."""
    return D.punkt(C.E1_SEED, C.E1_MARKE, C.DEFAULT_SIMS, "stark")["beispiele"][partie]


def stellung(partie: int, zug: int) -> tuple:
    """(Zugfolge bis zum Stand, tatsächlich verwendete Zugzahl). Die Stellung ist nie beendet: höchstens ein Zug vor dem Ende."""
    spiel = beispiel_partie(partie)
    k = max(0, min(int(zug), len(spiel["zuege"]) - 1))
    return spiel["zuege"][:k], k


def analyse_stellung(partie: int, zug: int, sims: int) -> dict:
    """Netz-Suche und UCT stark mit gleich vielen Simulationen auf einer Stellung. Anteile je absolutem Feld in [0, 1]."""
    br = brett()
    zuege, k = stellung(partie, zug)
    me, op = br.stellungen([zuege])
    n = netz(C.E1_SEED, C.E1_MARKE)
    logit, wert = n(me, op)
    prior = azh_suche.softmax_maske(logit, br.frei(me, op))[0]
    N, W, _ = azh_suche.Suche(br).lauf(me, op, sims, n)
    bester = int(azh_suche.bester_zug(N, W)[0])
    netz_anteil = np.zeros(br.N)
    netz_prior = np.zeros(br.N)
    for a in range(br.N):
        netz_anteil[br.absolut(a, k)] = N[0, a] / N[0].sum()
        netz_prior[br.absolut(a, k)] = prior[a]
    u = uct("stark")
    rot, blau, farbe = azh_uct.absolute_steine(u.br, zuege)
    besuche, uct_zug = u.besuche(rot, blau, farbe, sims, C.SEED_MESSUNG, partie * 64 + k)
    uct_anteil = np.array(besuche, float) / max(1, sum(besuche))
    return {"zuege": zuege, "k": k, "am_zug": k % 2, "wert": float(wert[0]), "prior": netz_prior, "netz": netz_anteil,
            "uct": uct_anteil, "netz_zug": br.absolut(bester, k), "uct_zug": int(uct_zug), "partie_zuege": beispiel_partie(partie)["zuege"]}


def feld_name(x: int, n: int = C.N_BRETT) -> str:
    """Spalte als Buchstabe, Zeile als Zahl (a1 oben links)."""
    return f"{chr(ord('a') + x % n)}{x // n + 1}"


# ----- Verdikte -----

def verdict_stellung(netz_zug: int, uct_zug: int, netz_anteil: float, uct_anteil: float, wert: float) -> tuple:
    """`netz_anteil`/`uct_anteil`: Anteil der Besuche auf dem jeweils eigenen Zug; `wert`: Bewertung des Netzes aus Sicht des Spielers am Zug."""
    lage = "klar im Vorteil" if wert > 0.5 else "leicht im Vorteil" if wert > 0.1 else "klar im Nachteil" if wert < -0.5 else "leicht im Nachteil" if wert < -0.1 else "ausgeglichen"
    bewertung = f"Das Netz bewertet die Stellung mit **{komma(wert, 2)}** auf der Skala −1 bis +1: Der Spieler am Zug steht nach seiner Einschätzung **{lage}**."
    if netz_zug == uct_zug:
        return "info", (f"Beide Suchen wählen **{feld_name(netz_zug)}** (Netz: {komma(100 * netz_anteil, 0)} % der Besuche, UCT: {komma(100 * uct_anteil, 0)} %). {bewertung}")
    return "info", (f"Die Suchen sind sich uneins: mit Netz **{feld_name(netz_zug)}** ({komma(100 * netz_anteil, 0)} % der Besuche), ohne Netz **{feld_name(uct_zug)}** "
                    f"({komma(100 * uct_anteil, 0)} %). Welcher Zug der bessere ist, sagt diese Ansicht nicht: Ganze Partien (Experiment 2) zeigen, welche Suche insgesamt stärker spielt, nicht welcher Zug hier besser ist. {bewertung}")


def verdict_budget(sims: int, marke: int, gegner_name: str, punkte: list, ohne_netz_unten: float = 50.0, zeitgleich: tuple = None) -> tuple:
    """`punkte`: Punkte des Netzes je Zufalls-Seed (Prozent). `zeitgleich`: (UCT-Durchläufe, Punkte je Seed) bei etwa gleicher Rechenzeit, nur gegen UCT stark."""
    text = (f"Mit **{sims}** Simulationen je Zug für beide Seiten holt das Netz (Stand {ganz(marke)} Partien) gegen {gegner_name} **{paar(punkte)} %** der Punkte "
            "(Zufalls-Seed 1 / 2; 50 % wäre gleich stark).")
    if zeitgleich:
        text += f" Bei etwa gleicher Rechenzeit (UCT stark mit **{ganz(zeitgleich[0])}** Durchläufen) sind es **{paar(zeitgleich[1])} %**."
    if min(punkte) > ohne_netz_unten:
        if zeitgleich and max(zeitgleich[1]) < ohne_netz_unten:
            return "warning", text + " Bei gleicher Zeit liegt hier also die Suche ohne Netz vorn."
        if zeitgleich and min(zeitgleich[1]) <= ohne_netz_unten:
            return "info", text + " Bei gleicher Zeit ist der Vorsprung hier nicht bei beiden Netzen da."
        return "success", text
    if max(punkte) < ohne_netz_unten:
        return "warning", text + " Hier ist die Suche ohne Netz stärker."
    return "info", text + " Die beiden Netze liegen auf verschiedenen Seiten von 50 %."


def verdict_verlauf(sims_werte: list, punkte: list) -> tuple:
    """`punkte[i]`: Punkte je Seed bei `sims_werte[i]`. Aussage über den Verlauf von der kleinsten zur größten Zahl der Simulationen.
    „In jedem Schritt“ heißt: bei beiden Netzen sinkt der Wert von jeder Zahl zur nächsten."""
    erste = sum(punkte[0]) / len(punkte[0])
    letzte = sum(punkte[-1]) / len(punkte[-1])
    zahlen = ", ".join(f"{ganz(s)}: {paar(p)}" for s, p in zip(sims_werte, punkte))
    faellt_ueberall = all(a > b for i in range(len(punkte) - 1) for a, b in zip(punkte[i], punkte[i + 1]))
    if letzte < erste - 2 and faellt_ueberall:
        mitte = "".join(f" über {ganz(s)}" for s in sims_werte[1:-1])
        return "info", (f"Von {ganz(sims_werte[0])}{mitte} zu {ganz(sims_werte[-1])} Simulationen holt das Netz in jedem Schritt **weniger** Punkte "
                        f"(Punkte in Prozent, Seeds 1 / 2, je Simulationszahl {zahlen}).")
    if letzte < erste - 2:
        return "info", f"Von {ganz(sims_werte[0])} zu {ganz(sims_werte[-1])} Simulationen sinkt der Vorsprung, aber nicht bei beiden Netzen in jedem Schritt (Punkte in Prozent, Seeds 1 / 2: {zahlen})."
    if letzte > erste + 2:
        return "info", f"Von {ganz(sims_werte[0])} zu {ganz(sims_werte[-1])} Simulationen wächst der Vorsprung (Punkte in Prozent, Seeds 1 / 2: {zahlen})."
    return "info", f"Der Vorsprung ändert sich über die Simulationszahlen kaum (Punkte in Prozent, Seeds 1 / 2: {zahlen})."


def verdict_zeit(zeilen: list) -> tuple:
    """`zeilen`: je Netz-Budget (Simulationen, UCT-Durchläufe mit etwa gleicher Rechenzeit, Punkte je Seed)."""
    teile = ", ".join(f"mit {ganz(s)} Netz-Simulationen (gegen {ganz(n)} Durchläufe ohne Netz) **{paar(p)} %**" for s, n, p in zeilen)
    text = f"**Bei etwa gleicher Rechenzeit** holt das Netz {teile} (Punkte, Zufalls-Seed 1 / 2)."
    werte = [v for _, _, p in zeilen for v in p]
    if min(werte) > 50:
        return "success", text + " Auch so liegt das Netz in diesen Messungen vorn."
    if max(werte) < 50:
        return "warning", text + " Bei gleicher Zeit ist hier die Suche ohne Netz stärker."
    return "info", text + " Ob das Netz bei gleicher Zeit vorn liegt, hängt hier vom Budget oder vom Netz ab."


def verdict_kern(punkte_klein: list, punkte_gross: list, sims_klein: int, sims_gross: int, ohne_suche: list, sims_gegner_ohne: int) -> tuple:
    """Die Schlagzeile: Vorsprung bei kleinem und großem Budget, und das Netz ganz ohne Suche."""
    text = (f"Bei gleich vielen Simulationen holt das Netz gegen die starke Baumsuche ohne Netz **{paar(punkte_klein)} %** ({ganz(sims_klein)} Simulationen) und "
            f"**{paar(punkte_gross)} %** ({ganz(sims_gross)} Simulationen). Ganz ohne Suche holt die Zugbewertung des Netzes gegen dieselbe Baumsuche mit {ganz(sims_gegner_ohne)} "
            f"Simulationen **{paar(ohne_suche)} %** (Punkte, Zufalls-Seed 1 / 2).")
    if min(punkte_klein) > 50 and min(punkte_gross) > 50:
        art = "success"
    else:
        art = "info"
    return art, text


def hand_beispiel() -> dict:
    """Rechenbeispiel der PUCT-Auswahl an einem Knoten mit drei Zügen (Zahlen frei gewählt, Formel aus azh_suche)."""
    c, gesamt = azh_suche.C_PUCT, 20
    roh = [("A", 0.50, 14, 0.10), ("B", 0.30, 5, 0.25), ("C", 0.20, 1, -0.05)]
    zeilen = [{"zug": z, "p": p, "n": n, "q": q, "u": c * p * (gesamt + 1) ** 0.5 / (1 + n)} for z, p, n, q in roh]
    return {"c": c, "gesamt": gesamt, "zeilen": zeilen, "beste": max(zeilen, key=lambda z: z["q"] + z["u"])["zug"], "beste_q": max(zeilen, key=lambda z: z["q"])["zug"]}
