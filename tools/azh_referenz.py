"""PyTorch-Ausgaben der gespeicherten Netze für den Vergleich in tests/test_netz.py (ohne torch in der CI).

    python tools/azh_referenz.py        # schreibt tests/referenz_netz.npz

Die Gewichte werden aus den float16-Dateien gelesen, also genau die, mit denen die Demo rechnet. Die Stellungen: 40 je Netz nach 4 bis 12 Zufallszügen (SplitMix64, Strom 3)."""

import sys
from pathlib import Path

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))
sys.path.insert(0, str(ORDNER / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import azh_brett  # noqa: E402
import azh_constants as C  # noqa: E402
import azh_netz  # noqa: E402
import azh_rng  # noqa: E402
import azh_train as T  # noqa: E402


def stellungen():
    br = azh_brett.Brett(C.N_BRETT)
    zuege = []
    for steine in (4, 7, 10, 12):
        zuege += azh_brett.eroeffnungen(br, 10, steine, 77 + steine, azh_rng.STROM_EROEFFNUNG_PRUEFUNG)
    return br, br.stellungen(zuege)


def main():
    br, (me, op) = stellungen()
    aus = {"me": me, "op": op}
    for seed in C.SEEDS:
        for marke in (C.MARKEN[0], C.MARKEN[-1]):
            d = azh_netz.lade(ORDNER / "gewichte" / f"azh_s{seed}_p{marke}.npz")
            n, c, l = (int(x) for x in d["meta"])
            netz = T.Netz(n, T.Folge(1, azh_rng.STROM_GEWICHTE), C=c, L=l)
            netz.load_state_dict({k: torch.from_numpy(v) for k, v in d.items() if k != "meta"}, strict=False)
            netz.eval()
            with torch.inference_mode():
                logit, v = netz(*[torch.from_numpy(br.bits_aus(x)) for x in (me, op)])
            aus[f"logit_{seed}_{marke}"] = logit.numpy().astype(np.float32)
            aus[f"v_{seed}_{marke}"] = v.numpy().astype(np.float32)
    np.savez_compressed(ORDNER / "tests" / "referenz_netz.npz", **aus)
    print("geschrieben:", len(me), "Stellungen,", len(C.SEEDS) * 2, "Netze")


if __name__ == "__main__":
    main()
