"""Zugriff auf die vorgerechneten Messwerte (azh_daten.json, erzeugt von tools/azh_messen.py) und die Zahlenformate der Demo."""

import json
from functools import lru_cache
from pathlib import Path

ORDNER = Path(__file__).resolve().parent
DATEI = ORDNER / "azh_daten.json"


@lru_cache(maxsize=1)
def daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def gewichte(seed: int, marke: int) -> Path:
    return ORDNER / "gewichte" / f"azh_s{seed}_p{marke}.npz"


def abschnitt(name: str):
    return daten()[name]


def punkt(seed: int, marke: int, sims: int, gegner: str) -> dict:
    """Ein Messpunkt der Hauptmessung (Netz und UCT mit gleich vielen Simulationen)."""
    for z in daten()["partien"]:
        if z["seed"] == seed and z["marke"] == marke and z["sims"] == sims and z["gegner"] == gegner and z["sims_uct"] == sims:
            return z
    raise KeyError((seed, marke, sims, gegner))


def hat_punkt(marke: int, sims: int, gegner: str) -> bool:
    return any(z["marke"] == marke and z["sims"] == sims and z["gegner"] == gegner for z in daten()["partien"])


def punkte_je_seed(marke: int, sims: int, gegner: str) -> list:
    """[Punkte Seed 1, Punkte Seed 2] in Prozent."""
    return [punkt(s, marke, sims, gegner)["punkte"] for s in sorted({z["seed"] for z in daten()["partien"]})]


def ohne_suche(seed: int, marke: int, gegner: str) -> dict:
    for z in daten()["ohne_suche"]:
        if z["seed"] == seed and z["marke"] == marke and z["gegner"] == gegner:
            return z
    raise KeyError((seed, marke, gegner))


def zeitgleich(seed: int, marke: int, sims: int) -> dict:
    """Netz mit `sims` Simulationen gegen UCT stark mit so vielen Durchläufen, wie etwa gleich lange rechnen (`sims_uct`)."""
    for z in daten()["zeitgleich"]:
        if z["seed"] == seed and z["marke"] == marke and z["sims"] == sims:
            return z
    raise KeyError((seed, marke, sims))


def zeitgleich_je_seed(marke: int, sims: int) -> list:
    return [zeitgleich(s, marke, sims)["punkte"] for s in sorted({z["seed"] for z in daten()["zeitgleich"]})]


def faktor(sims: int) -> dict:
    """Zeitmessung zu einem Netz-Budget: sims_uct, netz_s, uct_s (Median je Zug)."""
    for z in daten()["faktor"]:
        if z["sims"] == sims:
            return z
    raise KeyError(sims)


def training(seed: int, marke: int) -> dict:
    for z in daten()["training"]:
        if z["seed"] == seed and z["marke"] == marke:
            return z
    raise KeyError((seed, marke))


def zeit(verfahren: str, sims: int) -> dict:
    for z in daten()["zeiten"]:
        if z["verfahren"] == verfahren and z["sims"] == sims:
            return z
    raise KeyError((verfahren, sims))


def komma(x: float, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(x: int) -> str:
    """Tausenderabstand als geschütztes Leerzeichen."""
    return f"{int(x):,}".replace(",", "\u00a0")


def paar(werte, stellen: int = 1) -> str:
    """"94,5 / 95,0" für die beiden Zufalls-Seeds."""
    return " / ".join(komma(w, stellen) for w in werte)
