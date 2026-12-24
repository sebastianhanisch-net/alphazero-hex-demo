"""Training des Netzes nur aus Partien gegen sich selbst (PyTorch auf der Grafikkarte, Suche in numpy aus dem Demo-Code).

Aufruf (im Ordner der Demo):  python tools/azh_train.py <zufalls-seed> <partien> <marke,marke,...> [--n 6]
Schreibt je Marke `gewichte/azh_s<seed>_p<marke>.npz` (Gewichte in float16) und `tools/training_azh_s<seed>.jsonl`.

Ablauf: 1 024 Partien im Gleichschritt, 64 Simulationen je Zug, Dirichlet-Rauschen an der Wurzel, die ersten N/4 Züge werden aus den Besuchsanteilen gezogen, die
Hälfte der Partien beginnt nach 2 nicht aufgezeichneten Zufallszügen. Ziele: Besuchsanteile (Zugbewertung) und Ausgang der Partie (Bewertung). Puffer 300 000 Stellungen,
8 Lernschritte zu 512 Stellungen je Halbzug-Runde, 180-Grad-Drehung als Datenvermehrung, Lernrate 2e-3, ab 65 % der Partien 5e-4.
Der Zufall ist SplitMix64; die Rechnung auf der Grafikkarte ist trotzdem nicht bitgleich wiederholbar (Gleitkomma, atomare Summen)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import azh_brett  # noqa: E402
import azh_rng  # noqa: E402
import azh_suche  # noqa: E402

torch.set_num_threads(1)
GERAET = "cuda" if torch.cuda.is_available() else "cpu"
KANAELE, SCHICHTEN = 48, 7
SIMS, PARTIEN_PARALLEL, STAPEL, PUFFER = 64, 1024, 512, 300_000
LECK = 0.1


class Folge:
    """Fortlaufende Werte eines SplitMix64-Stroms."""

    def __init__(self, seed, strom):
        self.seed, self.strom, self.z = seed, strom, 0

    def u(self, form):
        anz = int(np.prod(form))
        a = azh_rng.uniform(self.seed, self.strom, 0, np.arange(self.z, self.z + anz, dtype=np.uint64))
        self.z += anz
        return a.reshape(form)

    def normal(self, form):
        anz = int(np.prod(form))
        a = azh_rng.normal(self.seed, self.strom, 0, np.arange(self.z, self.z + anz, dtype=np.uint64))
        self.z += anz
        return a.reshape(form)


class Netz(nn.Module):
    def __init__(self, n, zufall, C=KANAELE, L=SCHICHTEN):
        super().__init__()
        self.n, self.C, self.L = n, C, L
        for l in range(L):
            setattr(self, f"conv{l}", nn.Conv2d(7 if l == 0 else C, C, 3, padding=1))
        self.pol = nn.Conv2d(C, 1, 1)
        self.val = nn.Conv2d(C, 4, 1)
        self.f1 = nn.Linear(4 * n * n, 64)
        self.f2 = nn.Linear(64, 1)
        maske = torch.ones(1, 1, 3, 3)
        maske[0, 0, 0, 0] = 0
        maske[0, 0, 2, 2] = 0
        self.register_buffer("maske", maske)
        rand = torch.zeros(4, n, n)
        rand[0, 0, :] = 1
        rand[1, n - 1, :] = 1
        rand[2, :, 0] = 1
        rand[3, :, n - 1] = 1
        self.register_buffer("rand", rand)
        self.register_buffer("bits", torch.arange(n * n))
        with torch.no_grad():                          # Anfangsgewichte aus SplitMix64
            for name, p in self.named_parameters():
                if name.endswith("bias"):
                    p.zero_()
                    continue
                ein = p[0].numel() * (7 / 9 if name.startswith("conv") else 1)
                skala = np.sqrt(2.0 / ein)
                if name.startswith("conv") and name != "conv0.weight":
                    skala *= 0.5
                if name.startswith("pol") or name.startswith("f2"):
                    skala *= 0.1
                p.copy_(torch.from_numpy((zufall.normal(tuple(p.shape)) * skala).astype(np.float32)))

    def forward(self, m, o):
        """m, o: [B, N] Gleitkomma (eigene / gegnerische Steine)."""
        B, n = m.shape[0], self.n
        x = torch.cat([torch.stack([m, o, 1 - m - o], 1).view(B, 3, n, n), self.rand.expand(B, 4, n, n)], 1)
        for l in range(self.L):
            conv = getattr(self, f"conv{l}")
            z = torch.relu(nn.functional.conv2d(x, conv.weight * self.maske, conv.bias, padding=1))
            x = x + z if l else z
        logit = self.pol(x).flatten(1)
        v = nn.functional.leaky_relu(self.val(x), LECK).flatten(1)          # Kopf mit Leck: mit ReLU starben Kanäle
        return logit, torch.tanh(self.f2(nn.functional.leaky_relu(self.f1(v), LECK)))[:, 0]

    def entpacke(self, me, op):
        a = torch.from_numpy(np.stack([me, op]).astype(np.int64)).to(GERAET, non_blocking=True)
        b = ((a[..., None] >> self.bits) & 1).float()
        return b[0], b[1]

    def gewichte(self):
        d = {k: (v * self.maske if k.startswith("conv") and k.endswith("weight") else v).detach().cpu().numpy()
             for k, v in self.state_dict().items() if k not in ("maske", "rand", "bits")}
        d["meta"] = np.array([self.n, self.C, self.L])
        return d

    def speichere(self, pfad):
        d = self.gewichte()
        np.savez_compressed(pfad, **{k: (v if k == "meta" else v.astype(np.float16)) for k, v in d.items()})


def bewerter(netz):
    def f(me, op):
        with torch.inference_mode():
            logit, v = netz(*netz.entpacke(me, op))
            aus = torch.cat([logit, v[:, None]], 1).cpu().numpy()
        return aus[:, :-1], aus[:, -1]
    return f


def lauf(seed, ziel_partien, marken, n=6, ausgabe=None, stem="azh"):
    br = azh_brett.Brett(n)
    A = br.N
    netz = Netz(n, Folge(seed, azh_rng.STROM_GEWICHTE)).to(GERAET)
    opt = torch.optim.AdamW(netz.parameters(), lr=2e-3, weight_decay=1e-4, fused=(GERAET == "cuda"))
    bewerte = bewerter(netz)
    suche = azh_suche.Suche(br)
    z_rausch, z_zug = Folge(seed, azh_rng.STROM_RAUSCHEN), Folge(seed, azh_rng.STROM_ZUGWAHL)
    z_start, z_stapel = Folge(seed, azh_rng.STROM_TRAINING_START), Folge(seed, azh_rng.STROM_STAPEL)
    B = PARTIEN_PARALLEL
    temp_zuege = max(4, A // 4)
    p_me, p_op = np.zeros(PUFFER, np.uint64), np.zeros(PUFFER, np.uint64)
    p_pi, p_z = np.zeros((PUFFER, A), np.float32), np.zeros(PUFFER, np.float32)
    voll = zeiger = 0
    me, op = np.zeros(B, np.uint64), np.zeros(B, np.uint64)
    h_me, h_op = np.zeros((B, A), np.uint64), np.zeros((B, A), np.uint64)
    h_pi = np.zeros((B, A, A), np.float32)
    laenge = np.zeros(B, np.int64)          # aufgezeichnete Halbzüge
    zug_nr = np.zeros(B, np.int64)

    def neustart(welche):
        me[welche], op[welche], laenge[welche], zug_nr[welche] = 0, 0, 0, 0
        w = welche[z_start.u((len(welche),)) < 0.5]
        for _ in range(2):
            if not len(w):
                break
            frei = br.frei(me[w], op[w])
            a = np.where(frei, z_start.u((len(w), A)), -1).argmax(1)
            m2, o2, _ = br.zug(me[w], op[w], a)
            me[w], op[w] = m2, o2
            zug_nr[w] += 1

    neustart(np.arange(B))
    netz.train()
    marken = sorted(set([m for m in marken if m < ziel_partien] + [ziel_partien]))
    partien = positionen = schritte = runde = 0
    s_spiel = s_lern = 0.0
    lp = lv = 0.0
    log_pfad = Path(ausgabe or ORDNER / "tools") / f"training_{stem}_s{seed}.jsonl"
    log = open(log_pfad, "w", encoding="utf-8")
    t0 = time.time()
    while marken:
        ta = time.time()
        N, W, _ = suche.lauf(me, op, SIMS, bewerte, rauschen=z_rausch.normal)
        pi = N / N.sum(1, keepdims=True)
        kum = pi.cumsum(1)
        gezogen = np.minimum((kum <= (z_zug.u((B,)) * kum[:, -1])[:, None]).sum(1), A - 1)
        a = np.where(zug_nr < temp_zuege, gezogen, azh_suche.bester_zug(N, W))
        a = np.where(br.frei(me, op)[np.arange(B), a], a, pi.argmax(1))
        i = np.arange(B)
        h_me[i, laenge], h_op[i, laenge], h_pi[i, laenge] = me, op, pi
        laenge += 1
        zug_nr += 1
        m2, o2, sieg = br.zug(me, op, a)
        me[:], op[:] = m2, o2
        fertig = np.flatnonzero(sieg)
        if len(fertig):
            T = laenge[fertig]
            g = np.repeat(fertig, T)
            t = np.concatenate([np.arange(x) for x in T])
            z = np.where((np.repeat(T, T) - 1 - t) % 2 == 0, 1.0, -1.0)
            ziel = (zeiger + np.arange(len(g))) % PUFFER
            p_me[ziel], p_op[ziel], p_pi[ziel], p_z[ziel] = h_me[g, t], h_op[g, t], h_pi[g, t], z
            zeiger = (zeiger + len(g)) % PUFFER
            voll = min(PUFFER, voll + len(g))
            partien += len(fertig)
            positionen += len(g)
            neustart(fertig)
        tb = time.time()
        s_spiel += tb - ta
        runde += 1
        if voll >= 4096:
            lr = 2e-3 if partien < 0.65 * ziel_partien else 5e-4
            for g_ in opt.param_groups:
                g_["lr"] = lr
            summe = torch.zeros(2, device=GERAET)
            k = 8
            for _ in range(k):
                j = (z_stapel.u((STAPEL,)) * voll).astype(np.int64)
                m, o = netz.entpacke(p_me[j], p_op[j])
                ziel_pi = torch.from_numpy(p_pi[j]).to(GERAET)
                ziel_z = torch.from_numpy(p_z[j]).to(GERAET)
                dreh = torch.from_numpy(z_stapel.u((STAPEL,)) < 0.5).to(GERAET)[:, None]   # 180-Grad-Drehung
                m = torch.where(dreh, m.flip(1), m)
                o = torch.where(dreh, o.flip(1), o)
                ziel_pi = torch.where(dreh, ziel_pi.flip(1), ziel_pi)
                logit, v = netz(m, o)
                logit = logit.masked_fill((m + o) > 0, -30.0)
                v_pi = -(ziel_pi * torch.log_softmax(logit, 1)).sum(1).mean()
                v_z = ((v - ziel_z) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                (v_pi + v_z).backward()
                opt.step()
                summe += torch.stack([v_pi.detach(), v_z.detach()])
                schritte += 1
            lp, lv = (float(x) / k for x in summe.cpu())
        s_lern += time.time() - tb
        if runde % 25 == 0:
            print(f"Runde {runde}, Partien {partien}, Spiel {s_spiel:.0f} s, Lernen {s_lern:.0f} s, Verlust {lp:.3f} / {lv:.3f}", flush=True)
        while marken and partien >= marken[0]:
            marke = marken.pop(0)
            netz.speichere(ORDNER / "gewichte" / f"{stem}_s{seed}_p{marke}.npz")
            e = {"seed": seed, "marke": marke, "partien": partien, "positionen": positionen, "lernschritte": schritte, "runden": runde,
                 "minuten": round((time.time() - t0) / 60, 2), "sekunden_selbstspiel": round(s_spiel), "sekunden_lernen": round(s_lern),
                 "verlust_politik": round(lp, 3), "verlust_wert": round(lv, 3), "geraet": torch.cuda.get_device_name(0) if GERAET == "cuda" else "CPU"}
            log.write(json.dumps(e) + "\n")
            log.flush()
            print(json.dumps(e), flush=True)
    log.close()
    print("FERTIG", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("partien", type=int)
    p.add_argument("marken")
    p.add_argument("--n", type=int, default=6)
    a = p.parse_args()
    (ORDNER / "gewichte").mkdir(exist_ok=True)
    lauf(a.seed, a.partien, [int(x) for x in a.marken.split(",")], n=a.n)
