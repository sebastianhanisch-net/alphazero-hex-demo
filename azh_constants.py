"""Konstanten: Brett, Messaufbau, Reglerwerte, Presets und Farben."""

N_BRETT = 6                             # Brettseite
EROEFFNUNG_STEINE = 2                   # Zufallssteine zu Beginn jeder Messpartie
SEEDS = (1, 2)                          # Zufalls-Seeds des Trainings (je ein Netz)
MARKEN = (2500, 5000, 10000, 20000, 30000)        # Trainingsstände in Partien gegen sich selbst
SIMS_WERTE = (32, 128, 512)             # Simulationen je Zug (Netz und UCT gleich viele)
SIMS_OHNE_SUCHE = 1000                  # Gegner, wenn das Netz ohne Suche spielt
KONTROLL_SIMS = (128, 512)              # UCT stark gegen UCT pur
ABSTIMM_SIMS, ABSTIMM_EROEFFNUNGEN = 512, 100
MESS_EROEFFNUNGEN = 100                 # 200 Partien mit Seitentausch
KLEIN_EROEFFNUNGEN, KLEIN_SIMS = 4, 128             # kleiner UCT-Vergleich für die Tests
BEISPIEL_EROEFFNUNGEN = 2               # so viele Eröffnungen je Messpunkt werden als Partien gespeichert
SEED_MESSUNG, SEED_ABSTIMMUNG = 1000, 500

# Experiment 1: Stellungen aus gespeicherten Partien
E1_SIMS = SIMS_WERTE
E1_SEED = SEEDS[0]                      # gezeigtes Netz in Experiment 1
E1_PARTIEN = 4                          # so viele Partien stehen zur Auswahl
E1_MARKE = MARKEN[-1]

# Regler-Grenzen und Voreinstellungen
DEFAULT_SIMS = 128
DEFAULT_SIMS_E2 = 128
DEFAULT_MARKE = MARKEN[-1]
DEFAULT_PARTIE = 0
DEFAULT_ZUG = 6
DEFAULT_GEGNER = "stark"
GEGNER = ("stark", "pur")
GEGNER_NAMEN = {"stark": "UCT stark (RAVE, Brückenantwort)", "pur": "UCT pur (reine Zufallsläufe)"}
ZUG_MAX = 20                            # Höchstwert des Zug-Reglers (größere Werte werden auf das Partieende begrenzt)

COLOR_ROT, COLOR_BLAU = "#c0564b", "#3b6ea8"
COLOR_LEER = "#f1ece2"
COLOR_RAND = "#8d8576"
COLOR_NETZ, COLOR_UCT = "#2F6B65", "#c0564b"
COLOR_GEGNER = {"stark": "#c0564b", "pur": "#d99a3d"}

PRESETS = {
    "Fertiges Netz (Voreinstellung)": {},
    "Kaum gelernt": {"marke": MARKEN[0]},
    "Kleines Budget": {"sims": 32, "sims2": 32},
    "Großes Budget": {"sims": 512, "sims2": 512},
    "Gegen UCT pur": {"gegner": "pur"},
}
PRESET_HELP = {
    "Fertiges Netz (Voreinstellung)": "Netz nach 30 000 Partien, 128 Simulationen je Zug, Gegner UCT stark.",
    "Kaum gelernt": "Netz nach nur 2 500 Partien gegen sich selbst.",
    "Kleines Budget": "32 Simulationen je Zug für beide Seiten.",
    "Großes Budget": "512 Simulationen je Zug für beide Seiten.",
    "Gegen UCT pur": "Gegner ohne RAVE und ohne Brückenantwort: reine Zufallsläufe.",
}
