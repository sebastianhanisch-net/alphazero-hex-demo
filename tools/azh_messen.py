"""Messwerte der Demo (azh_daten.json): Abstimmung der Baumsuche ohne Netz, Partien Netz gegen UCT, Rechenzeiten. Gerechnet wird mit dem Code der Demo (numpy-Netz).

    python tools/azh_messen.py abstimmen            # UCT pur und stark auf eigenen Eröffnungen (Zufalls-Seed 500)
    python tools/azh_messen.py kontrolle            # UCT stark gegen UCT pur
    python tools/azh_messen.py partien              # Netz gegen UCT (Stände × Simulationen × Gegner × Zufalls-Seeds)
    python tools/azh_messen.py ohne_suche           # nur die Zugbewertung des Netzes gegen UCT
    python tools/azh_messen.py zeiten               # Rechenzeit je Zug (ein Prozess, unbelasteter Rechner)
    python tools/azh_messen.py faktor               # wie viele UCT-Durchläufe je Netz-Budget etwa gleich lange rechnen (ein Prozess)
    python tools/azh_messen.py zeitgleich           # Netz gegen UCT stark bei etwa gleicher Rechenzeit (Zahlen aus `faktor`)
    python tools/azh_messen.py --check [--voll]     # rechnet Messungen neu und vergleicht (--voll: alle Partien und die Kontrollzeilen;
                                                    # Abstimmung, Zeiten und Training werden nicht neu gerechnet)

Option `--prozesse K` (Voreinstellung 6): parallele Arbeitsprozesse, je ein BLAS-Thread. Abstimmung (Zufalls-Seed 500) und Messung (1000) benutzen verschiedene
Eröffnungen. Jede Eröffnung besteht aus 2 Zufallssteinen und wird zweimal mit getauschten Seiten gespielt."""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import numpy as np  # noqa: E402

import azh_brett  # noqa: E402
import azh_constants as C  # noqa: E402
import azh_netz  # noqa: E402
import azh_partien as P  # noqa: E402
import azh_rng  # noqa: E402
import azh_uct  # noqa: E402

DATEN = ORDNER / "azh_daten.json"


def lies() -> dict:
    return json.loads(DATEN.read_text(encoding="utf-8")) if DATEN.exists() else {}


def schreibe(abschnitt: str, wert):
    d = lies()
    d[abschnitt] = wert
    DATEN.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def brett():
    return azh_brett.Brett(C.N_BRETT)


def eroeffnungen(art: str, anzahl: int) -> list:
    seed, strom = {"messung": (C.SEED_MESSUNG, azh_rng.STROM_EROEFFNUNG_MESSUNG),
                   "abstimmung": (C.SEED_ABSTIMMUNG, azh_rng.STROM_EROEFFNUNG_ABSTIMMUNG)}[art]
    # Abstimmungs-Eröffnungen überspringen die Messeröffnungen: auf keiner Stellung wird abgestimmt und gemessen
    ohne = eroeffnungen("messung", C.MESS_EROEFFNUNGEN) if art == "abstimmung" else ()
    return azh_brett.eroeffnungen(brett(), anzahl, C.EROEFFNUNG_STEINE, seed, strom, ohne)


def uct_aus(cfg: dict) -> azh_uct.Uct:
    return azh_uct.Uct(C.N_BRETT, **cfg)


def netz_pfad(seed: int, marke: int) -> Path:
    return ORDNER / "gewichte" / f"azh_s{seed}_p{marke}.npz"


# ----- Aufgaben für die Arbeitsprozesse -----

def _duell_uct(args):
    """UCT gegen UCT auf einem Teil der Eröffnungen; Punkte je Partie."""
    cfg_a, cfg_b, sims, offs, erste, seed_a, seed_b = args
    b = brett()
    er = eroeffnungen(offs, erste[1])[erste[0]:erste[1]]
    ua, ub = uct_aus(cfg_a), uct_aus(cfg_b)

    def spieler(uct, seed):
        def zug(listen, nummern):
            aus = []
            for z, nr in zip(listen, nummern):
                rot, blau, farbe = azh_uct.absolute_steine(uct.br, z)
                aus.append(uct.zug(rot, blau, farbe, sims, seed, (int(nr) + 2 * erste[0]) * 64 + len(z)))
            return aus
        return zug

    punkte, _, _ = P.spiele(b, spieler(ua, seed_a), spieler(ub, seed_b), er)
    return punkte.tolist()


def duell_uct(pool, prozesse, cfg_a, cfg_b, sims, art, anzahl, seed_a, seed_b):
    teil = max(1, anzahl // (4 * prozesse))
    jobs = [(cfg_a, cfg_b, sims, art, (i, min(i + teil, anzahl)), seed_a, seed_b) for i in range(0, anzahl, teil)]
    punkte = [p for r in pool.map(_duell_uct, jobs) for p in r]
    return P.mittel_se(punkte)


def _partien_netz(job):
    """Ein Messpunkt: Netz (seed, marke) mit sims gegen UCT (gegner) mit sims_uct."""
    seed, marke, sims, gegner, sims_uct, cfg, anzahl = job
    b = brett()
    netz = azh_netz.Netz(netz_pfad(seed, marke))
    er = eroeffnungen("messung", anzahl)
    uct = uct_aus(cfg)
    t0 = time.time()
    punkte, listen, sieger = P.spiele(b, P.netz_spieler(b, netz, sims), P.uct_spieler(uct, sims_uct, C.SEED_MESSUNG), er)
    m, se = P.mittel_se(punkte)
    erste_partien = [{"zuege": listen[i], "sieger": sieger[i], "netz_ist_rot": i % 2 == 0} for i in range(2 * C.BEISPIEL_EROEFFNUNGEN)]
    return {"seed": seed, "marke": marke, "sims": sims, "sims_uct": sims_uct, "gegner": gegner, "punkte": round(m, 2), "se": round(se, 2),
            "partien": len(punkte), "sekunden": round(time.time() - t0, 1), "halbzuege_mittel": round(float(np.mean([len(z) for z in listen])), 2),
            "beispiele": erste_partien}


def _jobs(sorten, cfg_alle, anzahl):
    return [(seed, marke, sims, g, sims_uct, cfg_alle[g], anzahl) for seed, marke, sims, g, sims_uct in sorten]


# ----- Unterbefehle -----

def abstimmen(pool, prozesse):
    """Stimmt beide Gegner auf Abstimmungs-Eröffnungen ab: jede Einstellung spielt gegen die bisher beste, besser als 50 % plus ein Standardfehler wird übernommen."""
    ergebnis = {"eroeffnungen": C.ABSTIMM_EROEFFNUNGEN, "sims": C.ABSTIMM_SIMS, "seed": C.SEED_ABSTIMMUNG, "verlauf": []}
    start = {"stark": {"c": 0.0, "rave": 0.05, "bruecke": True, "ausbau": 1}, "pur": {"c": 0.7, "rave": -1.0, "bruecke": False, "ausbau": 1}}
    reihen = {"stark": [("c", [0.1, 0.3]), ("rave", [0.0125, 0.2]), ("ausbau", [4, 12]), ("c", [0.03, 0.2]), ("rave", [0.025, 0.1])],
              "pur": [("c", [0.35, 0.5, 1.0, 1.4]), ("ausbau", [4, 12]), ("c", [0.5, 0.85])]}
    for name, folge in reihen.items():
        beste = dict(start[name])
        for schluessel, werte in folge:
            for w in werte:
                kandidat = {**beste, schluessel: w}
                if kandidat == beste:
                    continue
                m, se = duell_uct(pool, prozesse, kandidat, beste, C.ABSTIMM_SIMS, "abstimmung", C.ABSTIMM_EROEFFNUNGEN, 11, 12)
                uebernommen = m > 50 + se
                ergebnis["verlauf"].append({"gegner": name, "kandidat": kandidat, "gegen": dict(beste), "punkte": round(m, 2), "se": round(se, 2), "uebernommen": uebernommen})
                print(name, schluessel, w, f"{m:.1f} ± {se:.1f}", "übernommen" if uebernommen else "", flush=True)
                if uebernommen:
                    beste = kandidat
        ergebnis[name] = beste
        print(name, "gewählt:", beste, flush=True)
    schreibe("abstimmung", ergebnis)


def kontrolle(pool, prozesse):
    d = lies()
    stark, pur = d["abstimmung"]["stark"], d["abstimmung"]["pur"]
    zeilen = []
    for sims in C.KONTROLL_SIMS:
        m, se = duell_uct(pool, prozesse, stark, pur, sims, "messung", C.MESS_EROEFFNUNGEN, 21, 22)
        zeilen.append({"sims": sims, "punkte_stark": round(m, 2), "se": round(se, 2), "partien": 2 * C.MESS_EROEFFNUNGEN})
        print(zeilen[-1], flush=True)
    # kleiner, plattformfester Vergleich für die Tests (nur ganze Zahlen und Grundrechenarten)
    b = brett()
    er = eroeffnungen("messung", C.KLEIN_EROEFFNUNGEN)
    punkte, listen, _ = P.spiele(b, P.uct_spieler(uct_aus(stark), C.KLEIN_SIMS, 21), P.uct_spieler(uct_aus(pur), C.KLEIN_SIMS, 22), er)
    schreibe("kontrolle", {"zeilen": zeilen, "klein": {"sims": C.KLEIN_SIMS, "eroeffnungen": C.KLEIN_EROEFFNUNGEN, "punkte": punkte.tolist(), "zuege": listen}})


def messpunkte():
    """Alle (Seed, Marke, Simulationen Netz, Gegner, Simulationen UCT) der Hauptmessung."""
    punkte = []
    for seed in C.SEEDS:
        for marke in C.MARKEN:
            for sims in C.SIMS_WERTE:
                for g in ("stark", "pur"):
                    punkte.append((seed, marke, sims, g, sims))
    return punkte


def partien(pool, prozesse, seed=None):
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    jobs = _jobs([p for p in messpunkte() if seed is None or p[0] == seed], cfg, C.MESS_EROEFFNUNGEN)
    fertig = {(z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"]): z for z in d.get("partien", [])}
    offen = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in fertig]
    offen.sort(key=lambda j: -(j[2] + j[4]))          # große Aufgaben zuerst
    print(len(offen), "Messpunkte offen", flush=True)
    for z in pool.imap_unordered(_partien_netz, offen):
        fertig[(z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"])] = z
        print({k: z[k] for k in ("seed", "marke", "sims", "gegner", "punkte", "se", "sekunden")}, flush=True)
        schreibe("partien", sorted(fertig.values(), key=lambda x: (x["gegner"], x["seed"], x["marke"], x["sims"])))


def ohne_suche(pool, prozesse):
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    sorten = [(seed, marke, 1, g, C.SIMS_OHNE_SUCHE) for seed in C.SEEDS for marke in C.MARKEN for g in ("stark", "pur")]
    zeilen = sorted(pool.map(_partien_netz, _jobs(sorten, cfg, C.MESS_EROEFFNUNGEN)), key=lambda x: (x["gegner"], x["seed"], x["marke"]))
    for z in zeilen:
        print({k: z[k] for k in ("seed", "marke", "gegner", "punkte", "se")}, flush=True)
    schreibe("ohne_suche", zeilen)


def _zeit_stellungen(d: dict) -> list:
    """30 Stellungen aus den Beispielpartien des fertigen Netzes."""
    stellungen = []
    for z in d["partien"]:
        if z["seed"] == C.SEEDS[0] and z["marke"] == C.MARKEN[-1] and z["sims"] == 32:
            for spiel in z["beispiele"]:
                stellungen += [spiel["zuege"][:k] for k in range(2, len(spiel["zuege"]) - 1, 3)]
    return stellungen[:30]


def zeiten():
    """Zeit je Zug (Median und größter Wert) für Netz-Suche und UCT, auf Stellungen aus den Beispielpartien."""
    import statistics

    from azh_suche import Suche
    d = lies()
    b = brett()
    netz = azh_netz.Netz(netz_pfad(C.SEEDS[0], C.MARKEN[-1]))
    stellungen = _zeit_stellungen(d)
    suche = Suche(b)
    zeilen = []
    for sims in C.SIMS_WERTE:
        dauern = []
        for s in stellungen[:10 if sims > 1000 else 30]:
            me, op = b.stellungen([s])
            t = time.perf_counter()
            suche.lauf(me, op, sims, netz)
            dauern.append(time.perf_counter() - t)
        zeilen.append({"verfahren": "netz", "sims": sims, "median_s": round(statistics.median(dauern), 4), "max_s": round(max(dauern), 4), "stellungen": len(dauern)})
        print(zeilen[-1], flush=True)
    for g in ("stark", "pur"):
        uct = uct_aus(d["abstimmung"][g])
        for sims in C.SIMS_WERTE:
            dauern = []
            for i, s in enumerate(stellungen[:10 if sims > 1000 else 30]):
                rot, blau, farbe = azh_uct.absolute_steine(uct.br, s)
                t = time.perf_counter()
                uct.zug(rot, blau, farbe, sims, C.SEED_MESSUNG, i)
                dauern.append(time.perf_counter() - t)
            zeilen.append({"verfahren": f"uct_{g}", "sims": sims, "median_s": round(statistics.median(dauern), 4), "max_s": round(max(dauern), 4), "stellungen": len(dauern)})
            print(zeilen[-1], flush=True)
    schreibe("zeiten", zeilen)


def _rund(x: float) -> int:
    """Auf zwei geltende Ziffern."""
    e = 10 ** max(0, len(str(int(x))) - 2)
    return int(round(x / e) * e)


def _gleiche_zeit(netz_zeit, uct_zeit, stellungen: list, sims: int) -> dict:
    """Sucht die Zahl der UCT-Durchläufe, deren Zug im Median etwa so lange rechnet wie die Netz-Suche mit `sims` Simulationen. Netz und UCT werden
    Stellung für Stellung abwechselnd gemessen, damit Schwankungen der Rechnerlast beide treffen."""
    import statistics

    def messe(n):
        paare = [(netz_zeit(s, sims), uct_zeit(s, n, i)) for i, s in enumerate(stellungen)]
        return statistics.median(a for a, _ in paare), statistics.median(b for _, b in paare)

    n = sims
    for _ in range(3):
        tn, tu = messe(n)
        n = _rund(n * tn / tu)
    tn, tu = messe(n)
    return {"sims": sims, "sims_uct": n, "netz_s": round(tn, 4), "uct_s": round(tu, 4), "stellungen": len(stellungen)}


def faktor():
    """Schreibt je Netz-Budget die Zahl der UCT-Durchläufe mit etwa gleicher Rechenzeit (eine Stellung, ein Prozessorkern, fertiges Netz)."""
    from azh_suche import Suche
    d = lies()
    b = brett()
    netz = azh_netz.Netz(netz_pfad(C.SEEDS[0], C.MARKEN[-1]))
    stellungen = _zeit_stellungen(d)
    suche, uct = Suche(b), uct_aus(d["abstimmung"]["stark"])

    def netz_zeit(s, sims):
        me, op = b.stellungen([s])
        t = time.perf_counter()
        suche.lauf(me, op, sims, netz)
        return time.perf_counter() - t

    def uct_zeit(s, n, i):
        rot, blau, farbe = azh_uct.absolute_steine(uct.br, s)
        t = time.perf_counter()
        uct.zug(rot, blau, farbe, n, C.SEED_MESSUNG, i)
        return time.perf_counter() - t

    netz_zeit(stellungen[0], 32)        # Tabellen anlegen, bevor gemessen wird
    zeilen = []
    for sims in C.SIMS_WERTE:
        zeilen.append(_gleiche_zeit(netz_zeit, uct_zeit, stellungen, sims))
        print(zeilen[-1], flush=True)
    schreibe("faktor", zeilen)


def zeitgleich(pool, prozesse):
    """Netz mit s Simulationen gegen UCT stark mit so vielen Durchläufen, wie etwa gleich lange rechnen; alle Stände, beide Zufalls-Seeds."""
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}
    sorten = [(seed, marke, z["sims"], "stark", z["sims_uct"]) for seed in C.SEEDS for marke in C.MARKEN for z in d["faktor"]]
    fertig = {(z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"]): z for z in d.get("zeitgleich", [])}
    offen = sorted([j for j in _jobs(sorten, cfg, C.MESS_EROEFFNUNGEN) if j[:5] not in fertig], key=lambda j: -j[4])
    print(len(offen), "Messpunkte offen", flush=True)
    for z in pool.imap_unordered(_partien_netz, offen):
        fertig[(z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"])] = z
        print({k: z[k] for k in ("seed", "marke", "sims", "sims_uct", "punkte", "se", "sekunden")}, flush=True)
        schreibe("zeitgleich", sorted(fertig.values(), key=lambda x: (x["seed"], x["marke"], x["sims"])))


def sammle_training():
    zeilen = []
    for seed in C.SEEDS:
        pfad = ORDNER / "tools" / f"training_azh_s{seed}.jsonl"
        zeilen += [json.loads(z) for z in pfad.read_text(encoding="utf-8").splitlines() if z.strip()]
    schreibe("training", zeilen)


def check(voll: bool, pool, prozesse: int = 6):
    """Neu rechnen und vergleichen. Netzpartien sind nur auf derselben Plattform bitgleich (BLAS); UCT überall."""
    d = lies()
    cfg = {g: d["abstimmung"][g] for g in ("stark", "pur")}

    def schluessel(z):
        return (z["seed"], z["marke"], z["sims"], z["gegner"], z["sims_uct"])

    abschnitte = ("partien", "zeitgleich", "ohne_suche") if voll else ("partien", "zeitgleich")
    alt = {schluessel(z): z for a in abschnitte for z in d[a] if voll or (z["sims"] <= 128 and z["marke"] == C.MARKEN[-1])}
    jobs = _jobs(list(alt), cfg, C.MESS_EROEFFNUNGEN)
    fehler = 0
    for z in pool.imap_unordered(_partien_netz, jobs):
        k = schluessel(z)
        if abs(z["punkte"] - alt[k]["punkte"]) > 1e-9 or z["beispiele"] != alt[k]["beispiele"]:
            fehler += 1
            print("ABWEICHUNG", k, z["punkte"], "statt", alt[k]["punkte"], flush=True)
    if voll:
        for zeile in d["kontrolle"]["zeilen"]:
            m, _ = duell_uct(pool, prozesse, cfg["stark"], cfg["pur"], zeile["sims"], "messung", C.MESS_EROEFFNUNGEN, 21, 22)
            if abs(round(m, 2) - zeile["punkte_stark"]) > 1e-9:
                fehler += 1
                print("ABWEICHUNG Kontrolle", zeile["sims"], m, "statt", zeile["punkte_stark"], flush=True)
    b = brett()
    k = d["kontrolle"]["klein"]
    er = eroeffnungen("messung", k["eroeffnungen"])
    punkte_k, listen, _ = P.spiele(b, P.uct_spieler(uct_aus(cfg["stark"]), k["sims"], 21), P.uct_spieler(uct_aus(cfg["pur"]), k["sims"], 22), er)
    if punkte_k.tolist() != k["punkte"] or listen != k["zuege"]:
        fehler += 1
        print("ABWEICHUNG im kleinen UCT-Vergleich", flush=True)
    print(f"GEPRÜFT: {len(jobs)} Messpunkte und 1 UCT-Vergleich{' und die Kontrollzeilen' if voll else ''}, {fehler} Abweichungen")
    return fehler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("befehl", nargs="?", choices=["abstimmen", "kontrolle", "partien", "ohne_suche", "zeiten", "faktor", "zeitgleich", "training"])
    p.add_argument("--check", action="store_true")
    p.add_argument("--voll", action="store_true")
    p.add_argument("--prozesse", type=int, default=6)
    p.add_argument("--seed", type=int, help="partien: nur dieser Zufalls-Seed (die übrigen bleiben liegen)")
    a = p.parse_args()
    if a.befehl == "zeiten":
        zeiten()
        return
    if a.befehl == "faktor":
        faktor()
        return
    if a.befehl == "training":
        sammle_training()
        return
    with Pool(a.prozesse) as pool:
        if a.check:
            sys.exit(1 if check(a.voll, pool, a.prozesse) else 0)
        if a.befehl == "partien":
            partien(pool, a.prozesse, a.seed)
            return
        {"abstimmen": abstimmen, "kontrolle": kontrolle, "ohne_suche": ohne_suche, "zeitgleich": zeitgleich}[a.befehl](pool, a.prozesse)


if __name__ == "__main__":
    main()
