"""numpy-Netz gegen die gespeicherten PyTorch-Ausgaben (tools/azh_referenz.py). Toleranz statt Bitgleichheit, weil BLAS die Summen anders ordnet."""

from pathlib import Path

import numpy as np
import pytest

import azh_constants as C
import azh_daten as D
import azh_netz

REF = np.load(Path(__file__).resolve().parent / "referenz_netz.npz")


@pytest.mark.parametrize("seed", C.SEEDS)
@pytest.mark.parametrize("marke", [C.MARKEN[0], C.MARKEN[-1]])
def test_numpy_gleich_pytorch(seed, marke):
    netz = azh_netz.Netz(D.gewichte(seed, marke))
    logit, v = netz(REF["me"], REF["op"])
    assert np.abs(logit - REF[f"logit_{seed}_{marke}"]).max() < 2e-3
    assert np.abs(v - REF[f"v_{seed}_{marke}"]).max() < 1e-3


@pytest.mark.parametrize("seed", C.SEEDS)
def test_alle_gewichtsdateien_passen_zum_brett(seed):
    for marke in C.MARKEN:
        netz = azh_netz.Netz(D.gewichte(seed, marke))
        assert (netz.n, netz.C, netz.L) == (C.N_BRETT, 48, 7)
