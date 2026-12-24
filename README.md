# AlphaZero an Hex: Was bringt ein Netz der Suche? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-alphazero-hex-demo.streamlit.app/)**

Diese Demo gehört zur Konzeptreihe „Planen mit Modell“: Reinforcement Learning, das nach vorn schaut, bevor es handelt. Hier geschieht das an einem Brettspiel, **Hex** auf 6×6. Eine Baumsuche, die nur Zufallsläufe kennt (UCT), tritt gegen dieselbe Art
Suche an, die ein neuronales Netz fragt (PUCT). Das Netz hat **ausschließlich aus Partien gegen sich selbst** gelernt, nach dem Vorbild von AlphaZero, aber um Größenordnungen kleiner.

## Kernfrage

Was bringt ein Netz der Suche, wenn beide gleich viele Simulationen je Zug haben, und was bleibt davon, wenn beide etwa gleich lange rechnen dürfen?

## Befunde und Korrekturen

**Bei gleich vielen Simulationen hängt der Vorsprung des Netzes vom Budget ab.** Das fertige Netz holt gegen die starke Baumsuche ohne Netz mit 32 Simulationen je Zug 96,0 / 96,0 % der Punkte, mit 512 Simulationen noch 73,5 / 75,0 % (Zufalls-Seed 1 / 2). An jedem gemessenen Trainingsstand schrumpft der Vorsprung gegen UCT stark von 32 über 128 zu 512 Simulationen. Ein früh abgebrochenes Netz (2 500 Partien) verliert bei 512 Simulationen sogar: 45,0 / 40,5 %.

**Bei etwa gleicher Rechenzeit ist der Vorsprung deutlich kleiner.** Ein Netzzug mit 32 / 128 / 512 Simulationen kostet hier etwa so viel Zeit wie 190 / 630 / 2 100 Durchläufe ohne Netz. Bekommt die Suche ohne Netz so viele, holt das fertige Netz mit 32 Simulationen 80,5 / 79,5 %, mit 128 Simulationen 72,5 / 71,5 % und mit 512 Simulationen 66,0 / 67,0 % (Zufalls-Seed 1 / 2). Das fertige Netz liegt damit bei allen drei Budgets weiter vorn. An jedem Stand und bei jedem Budget ist der Wert aber kleiner als bei gleich vielen Simulationen, und früh abgebrochene Netze fallen hinter die Suche ohne Netz zurück: nach 2 500 Partien bei allen drei Budgets (40,0 / 44,5, 34,0 / 32,0 und 28,5 / 27,5 %), nach 5 000 Partien bei 128 und 512 Simulationen (49,5 / 48,0 und 46,5 / 43,0 %). Diese Faktoren gelten für diese Python-Umsetzung auf diesem Rechner.

Ganz ohne Suche, allein mit seiner Zugbewertung, holt das fertige Netz gegen UCT stark mit 1 000 Simulationen 59,5 / 57,0 % und gegen UCT pur mit 1 000 Simulationen 97,0 / 94,0 %.

## Modell

* **Hex 6×6:** Rot verbindet oben mit unten, Blau links mit rechts, ohne Unentschieden.
* **Netz:** 7 Faltungsschichten mit 48 Kanälen über die sechs Nachbarfelder, ein Kopf für die Zugbewertung, einer für den Ausgang. Gewichte als float16 im Ordner `gewichte/`.
* **Suche mit Netz:** PUCT (c = 1,5; unbesuchte Züge starten mit der Bewertung des Knotens minus 0,2), Zug mit den meisten Besuchen.
* **Training:** 1 024 Partien gleichzeitig, 64 Simulationen je Zug, Rauschen an der Wurzel, die Hälfte der Partien nach 2 Zufallszügen, Puffer 300 000 Stellungen, 180-Grad-Drehung als Datenvermehrung; je Zufalls-Seed (1 und 2) bis 30 000 Partien, Stände nach 2 500, 5 000, 10 000, 20 000, 30 000 Partien.
* **Zufall:** SplitMix64 in Suche, Eröffnungen und Abstimmung. Das Training läuft in PyTorch auf der Grafikkarte; Anfangsgewichte und Zufallszahlen kommen auch dort aus SplitMix64, die Rechnung selbst ist in PyTorch aber nicht garantiert bitgleich wiederholbar.

Die Formeln stehen im 📐-Expander der App.

## Methodik

| Baustein | Inhalt |
|---|---|
| Gegner „UCT stark“ | Zufallsläufe, RAVE, Brückenantwort, sofortiger Gewinnzug im Baum; abgestimmt bei 512 Durchläufen auf 100 Eröffnungen, die nicht in der Messung vorkommen (Zufalls-Seed 500). Ergebnis: c = 0,03, RAVE b = 0,05, neuer Knoten ab 4 Besuchen |
| Gegner „UCT pur“ | Zufallsläufe und Gewinnanteil mit Erkundung, ohne Hex-Kenntnis (c = 0,5, ebenso abgestimmt) |
| Messung | 100 Eröffnungen mit 2 Zufallssteinen, jede zweimal mit getauschten Seiten (200 Partien je Punkt), Zufalls-Seed 1000; Standardfehler über die Eröffnungen, höchstens 3,2 Punkte mit Suche und 3,3 Punkte ohne Suche |
| Live | Netz (numpy) und UCT (reines Python) für die Stellung in Experiment 1 |

Die Partienserien liegen vorgerechnet in `azh_daten.json` (`tools/azh_messen.py`, mit `--check`).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `azh_daten.json` und werden von `tests/test_claims.py` geprüft. Angegeben sind Punkte des Netzes in Prozent (50 % wäre gleich stark), Zufalls-Seed 1 / 2.

**Gegen UCT stark, gleich viele Simulationen je Zug**

| Trainingsstand (Partien) | 32 | 128 | 512 |
|---|---|---|---|
| 2 500 | 82,5 / 73,0 | 62,5 / 58,0 | 45,0 / 40,5 |
| 5 000 | 91,0 / 92,5 | 74,5 / 75,5 | 59,0 / 57,0 |
| 10 000 | 96,5 / 94,5 | 83,5 / 80,0 | 69,0 / 68,0 |
| 20 000 | 96,0 / 96,0 | 84,0 / 84,5 | 73,5 / 75,5 |
| 30 000 | 96,0 / 96,0 | 81,5 / 83,0 | 73,5 / 75,0 |

**Gegen UCT pur** (ohne Hex-Kenntnis)

| Trainingsstand (Partien) | 32 | 128 | 512 |
|---|---|---|---|
| 2 500 | 99,5 / 100,0 | 99,0 / 98,5 | 96,5 / 92,5 |
| 5 000 | 100,0 / 100,0 | 100,0 / 99,5 | 99,0 / 99,5 |
| 10 000 | 99,5 / 100,0 | 100,0 / 100,0 | 99,0 / 98,5 |
| 20 000 | 100,0 / 100,0 | 100,0 / 100,0 | 99,0 / 98,5 |
| 30 000 | 100,0 / 100,0 | 100,0 / 100,0 | 99,5 / 100,0 |

**Gegen UCT stark bei etwa gleicher Rechenzeit** (die Suche ohne Netz bekommt je Zug so viele Durchläufe, wie auf diesem Rechner etwa gleich lange rechnen)

| Trainingsstand (Partien) | 32 gegen 190 | 128 gegen 630 | 512 gegen 2 100 |
|---|---|---|---|
| 2 500 | 40,0 / 44,5 | 34,0 / 32,0 | 28,5 / 27,5 |
| 5 000 | 68,5 / 62,0 | 49,5 / 48,0 | 46,5 / 43,0 |
| 10 000 | 76,0 / 77,5 | 65,5 / 65,0 | 61,0 / 58,0 |
| 20 000 | 82,0 / 79,5 | 71,0 / 70,0 | 64,5 / 64,5 |
| 30 000 | 80,5 / 79,5 | 72,5 / 71,5 | 66,0 / 67,0 |

| Frage | Befund |
|---|---|
| Ist der starke Gegner wirklich stärker? | UCT stark holt gegen UCT pur bei 128 Simulationen 97,5 % und bei 512 Simulationen 97,0 % |
| Wie lange dauert das Training? | 30 000 Partien in 14,9 / 23,0 Minuten (GTX 1650, während auf dem Rechner auch Messungen liefen) |
| Wie lange dauert ein Zug? (ein Prozessorkern) | bei 512 Simulationen: Netz 0,33 s, UCT stark 0,07 s, UCT pur 0,04 s (Median) |

## Ehrliche Grenzen

* Brett 6×6; über größere Bretter ist nichts gemessen.
* Der Faktor für „etwa gleiche Zeit“ (32 Netz-Simulationen ≙ 190 Durchläufe, 128 Netz-Simulationen ≙ 630 Durchläufe, 512 Netz-Simulationen ≙ 2 100 Durchläufe) stammt aus einer Messung auf einem Prozessorkern dieses Rechners mit dem Netz in numpy und der Suche ohne Netz in reinem Python. Mit anderem Code oder Rechner verschiebt er sich, und damit auch der Vergleich.
* Außer der Brückenantwort im Zufallslauf kennt der Gegner ohne Netz keine virtuellen Verbindungen; stärkere klassische Hex-Programme sind nicht geprüft.
* Kein Löser: Über fehlerfreies Spiel sagt die Demo nichts.
* Zwei Trainings-Seeds; die Streuung zwischen Läufen ist nur grob bekannt.
* Gemessen wird nach 2 Zufallssteinen, nicht vom leeren Brett.
* Eine verkleinerte Nachbildung, kein AlphaZero in voller Größe: kleines Netz, wenige Simulationen im Training, anderes Lernverfahren für die Gewichte (AdamW).

## Befunde und Korrekturen gegenüber dem Plan

* Die Aussage des Plans (der Vorsprung des Netzes schrumpft mit dem Budget) hält in der neuen Messung. Alle Netze sind neu trainiert und neu gemessen; in README und App steht keine Zahl aus der Vormessung.
* Die Suche ohne Netz läuft in reinem Python (in der Vormessung in Java). Sie ist schnell genug, um in Experiment 1 live zu rechnen; die Partienserien bleiben vorgerechnet.
* Beide Gegner wurden neu abgestimmt. In einer ersten Fassung kamen 8 der 100 Abstimmungs-Eröffnungen auch in der Messung vor; jetzt überschneiden sie sich nicht.
* In derselben ersten Fassung fehlte der RAVE-Statistik der Gewinnzug, wenn die Suche in einem schon entschiedenen Knoten endete. Das ist behoben; alle Partien gegen die Suche ohne Netz sind neu gerechnet.
* Der Plan verglich nur bei gleich vielen Simulationen. Der Vergleich bei etwa gleicher Rechenzeit ist dazugekommen.
* Der Wertkopf des Netzes rechnet mit ReLU mit Leck (0,1) statt mit gewöhnlichem ReLU: In einem ersten Trainingslauf fielen damit Kanäle des Wertkopfes dauerhaft aus (sie gaben in allen geprüften Stellungen 0 aus). Der Lauf wurde verworfen und neu gestartet; er liegt nicht im Repo.

## Literatur

* D. Silver, T. Hubert, J. Schrittwieser u. a.: *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017, arXiv 1712.01815 (in Teilen gelesen; dort ohne Datenvermehrung durch Drehung und mit 800 Simulationen).
* T. Anthony, Z. Tian, D. Barber: *Thinking Fast and Slow with Deep Learning and Tree Search*, 2017, arXiv 1705.08439 (in Teilen gelesen; untersucht diese Kreislaufidee an Hex).

## Tests

170 Tests (`pytest tests/`), ohne PyTorch: Regeln, Suche und Netz gegen unabhängige Rechenwege (exakter Löser auf 3×3 und 4×4, PUCT als Schleife gegen die vektorisierte Fassung, langsam gerechnete Faltung gegen numpy), numpy gegen gespeicherte PyTorch-Ausgaben, Verdikte, Randfälle der Regler, Oberfläche (AppTest) und jede Messzahl dieser README gegen `azh_daten.json`.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `azh_brett.py` | Hex-Regeln (Bitbretter), Eröffnungen, Sicht des Spielers am Zug |
| `azh_suche.py` | PUCT für viele Partien gleichzeitig |
| `azh_uct.py` | Baumsuche ohne Netz (pur und stark), reines Python |
| `azh_netz.py` | Netz in numpy |
| `azh_partien.py` | Partienreihen mit Seitentausch, Standardfehler |
| `azh_daten.py`, `azh_evaluation.py`, `azh_visualization.py`, `azh_presets.py`, `azh_pdf_export.py`, `azh_constants.py`, `azh_rng.py`, `azh_layout.py` | Daten, Verdikte, Figuren, Regler, PDF, Konstanten, Zufall, Kopf |
| `modul_frisch.py` | lädt geänderte Module nach einem Update neu |
| `gewichte/` | 10 Gewichtsdateien (2 Zufalls-Seeds × 5 Stände, float16) |
| `tools/` | Training (PyTorch), Messung, Referenzausgaben |

## Bewusst nicht umgesetzt

Größere Bretter, virtuelle Verbindungen beim Gegner, ein exakter Löser für 6×6, Training im Browser. Das Lernen der Regeln selbst zeigt die Folgedemo zu MuZero.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

Nachrechnen: `python tools/azh_messen.py --check` (Stichprobe) bzw. `--check --voll` (alle Partienreihen und die Kontrollzeilen; Abstimmung, Zeitmessung und Training werden nicht neu gerechnet); Netzpartien sind nur auf derselben Plattform bitgleich. Training: `pip install torch`, dann `python tools/azh_train.py 1 30000 2500,5000,10000,20000`.

Gebaut mit Streamlit, Plotly, numpy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
