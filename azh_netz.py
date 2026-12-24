"""Das fertig trainierte Netz in reinem numpy (Vorwärtsrechnung). Trainiert wird in `tools/azh_train.py` mit PyTorch; `tests/test_netz.py` vergleicht beide an
gespeicherten PyTorch-Ausgaben.

Aufbau: 7 Eingabeebenen (eigene Steine, gegnerische Steine, leer, vier Randebenen), L Faltungsschichten mit C Kanälen über die Sechseck-Nachbarschaft (7 Felder des
3x3-Fensters, die zwei Ecken (−1,−1) und (+1,+1) fehlen), ReLU, ab der zweiten Schicht mit Sprungverbindung. Zwei Köpfe: Zugbewertung je Feld und geschätzter Ausgang.
Der Bewertungskopf rechnet mit ReLU mit Leck (0,1): Mit gewöhnlichem ReLU waren in einem ersten Lauf nach 5 000 Partien drei seiner vier Kanäle dauerhaft 0."""

import numpy as np

VERSATZ = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
NACHBARN = [k for k, o in enumerate(VERSATZ) if o not in ((-1, -1), (1, 1))]      # 7 Felder im 3x3-Kern


LECK = np.float32(0.1)


def _leck(x):
    """ReLU mit Leck: negative Werte werden mit 0,1 multipliziert statt auf 0 gesetzt."""
    return np.where(x > 0, x, LECK * x)


def lade(pfad):
    """Gewichtsdatei (.npz, Gewichte in float16) als dict mit float32."""
    with np.load(pfad) as d:
        return {k: (d[k] if k == "meta" else d[k].astype(np.float32)) for k in d.files}


def nachbar_index(n: int) -> np.ndarray:
    """[N, 7]: Nummer des Nachbarfelds je Kernplatz; N steht für "außerhalb des Bretts"."""
    N = n * n
    idx = np.full((N, len(NACHBARN)), N)
    for r in range(n):
        for c in range(n):
            for j, k in enumerate(NACHBARN):
                dr, dc = VERSATZ[k]
                if 0 <= r + dr < n and 0 <= c + dc < n:
                    idx[r * n + c, j] = (r + dr) * n + c + dc
    return idx


def rand_ebenen(n: int) -> np.ndarray:
    """[N, 4]: oben, unten, links, rechts."""
    e = np.zeros((4, n, n), np.float32)
    e[0, 0, :] = 1
    e[1, n - 1, :] = 1
    e[2, :, 0] = 1
    e[3, :, n - 1] = 1
    return e.reshape(4, n * n).T


class Netz:
    """Aufruf `netz(me, op)` mit uint64-Feldern [B] -> (logits [B, N], v [B])."""

    def __init__(self, gewichte):
        d = lade(gewichte) if isinstance(gewichte, (str, bytes)) or hasattr(gewichte, "__fspath__") else gewichte
        self.n, self.C, self.L = (int(x) for x in d["meta"])
        self.idx = nachbar_index(self.n)
        self.W, self.b = [], []
        for l in range(self.L):
            w = d[f"conv{l}.weight"]                       # (aus, ein, 3, 3)
            aus, ein = w.shape[:2]
            flach = w.reshape(aus, ein, 9)[:, :, NACHBARN]
            self.W.append(np.ascontiguousarray(flach.transpose(2, 1, 0).reshape(7 * ein, aus)))
            self.b.append(d[f"conv{l}.bias"])
        self.pw, self.pb = d["pol.weight"].reshape(-1), d["pol.bias"][0]
        self.vw, self.vb = d["val.weight"].reshape(4, -1), d["val.bias"]
        self.f1w, self.f1b, self.f2w, self.f2b = d["f1.weight"], d["f1.bias"], d["f2.weight"], d["f2.bias"]
        self.rand = rand_ebenen(self.n)
        self.bits = np.arange(self.n * self.n, dtype=np.uint64)

    def __call__(self, me, op):
        B, N = len(me), self.n * self.n
        m = ((me[:, None] >> self.bits) & np.uint64(1)).astype(np.float32)
        o = ((op[:, None] >> self.bits) & np.uint64(1)).astype(np.float32)
        x = np.concatenate([np.stack([m, o, 1 - m - o], axis=2), np.broadcast_to(self.rand, (B, N, 4))], axis=2)
        for l in range(self.L):
            c = x.shape[2]
            pad = np.concatenate([x, np.zeros((B, 1, c), np.float32)], axis=1)
            g = np.take(pad, self.idx.ravel(), axis=1).reshape(B * N, 7 * c)      # Nachbarn je Feld nebeneinander
            z = np.maximum(g @ self.W[l] + self.b[l], 0).reshape(B, N, -1)
            x = x + z if l else z
        logit = x @ self.pw + self.pb
        v = _leck(x @ self.vw.T + self.vb)                  # [B, N, 4]
        v = v.transpose(0, 2, 1).reshape(B, 4 * N)
        h = _leck(v @ self.f1w.T + self.f1b)
        return logit, np.tanh(h @ self.f2w.T + self.f2b)[:, 0]


class Stapelweise:
    """Teilt große Stapel in Portionen, damit die Zwischenfelder klein bleiben (nur beim Messen mit vielen Partien zugleich nötig)."""

    def __init__(self, netz, portion=64):
        self.netz, self.portion = netz, portion

    def __call__(self, me, op):
        if len(me) <= self.portion:
            return self.netz(me, op)
        teile = [self.netz(me[i:i + self.portion], op[i:i + self.portion]) for i in range(0, len(me), self.portion)]
        return np.concatenate([t[0] for t in teile]), np.concatenate([t[1] for t in teile])
