# Noch nicht im gemeinsamen Dokument "Dot Tuning – Research Notes" (Stand 2026-12-09)

Der Claude-Docs-Connector war in den Sitzungen vom 07.–09.12. nicht verbunden. Diese Punkte gehören
in "Umsetzungsstand im Code" bzw. "Offene Fragen & nächste Schritte"; danach diese Datei löschen.

## Umsetzungsstand im Code

| Schritt | Datei | Stand | Grundlage |
|---|---|---|---|
| Hardware Dilution Fridge: QDAC-II + QSwitch + MFLI, eigenständig (nur Treiber importiert, kein Dipper-Skript) | `ge_autotuning/hardware_dc.py` | fertig, mit nachgebauten Treibern getestet, noch nicht an echten Geräten | Schaltlogik (break before make, Relais zurücklesen) wie im getesteten Dipper-Skript `quantum_dot_qswitch.py` |
| Bondmaps 11030_A3 (Probe im Fridge, alle 24 Pins) und 17022_2_A2 (alle 24 Pins, MS1+MS2), logische Gates (UT = UT1+UT2, SU = US1+US2, SM = MS1+MS2, SD = DS1+DS2), Ströme der Pad-Paare addiert | `config.py` (`PINS_11030_A3`, `PINS_17022_2_A2`, `SAMPLES`) | fertig | Kurzschluss der Screening-Pads auf dem Chip (SU1–SU2, SM1–SM2, SD1–SD2) |
| Always-on-Proben: Turn-on durch Verarmen ab 0 V | `bringup.py` (B) | fertig, Simulation | Vorcharakterisierung bei 4 K: Rails schnüren bei ~+1,05…+1,15 V ab |
| Gate-Leckstrom relativ zu den QDAC-Offsets bei 0 V, Grenze 2 nA, 0,5 s Wartezeit (Kabel umladen) | `session.py`, `bringup.py` (A, A2) | fertig | QDAC-Offsets bis einige nA; 2 nA wie in der Schwellensuche der Dipper-Messungen |
| Messwert X = R·cos P, Vorzeichenprüfung (`CURRENT_SIGN`) | `hardware_dc.py`, `bringup.py` | fertig | – |
| Setup-Check bei 0 V: Geräte, QDAC-Ströme, MFLI zwischen allen Ohmic-Paaren | `check_setup.py` | fertig, mit nachgebauten Treibern getestet | Ohmic-Survey der Dipper-Messungen |
| Isolation der Rails in Schritt A: MFLI zwischen u- und d-Ohmic; leitend -> SM in 10-mV-Schritten Richtung Verarmung bis < 100 pA, dann +50 mV | `bringup.py` (`isolation_check`), `hardware_dc.py` (`DCReadout.read_cross`) | fertig, Simulation + nachgebaute Treiber | Setup-Check 11030_A3: alle Ohmic-Paare ~16 nA bei 0 V, auch u–d |
| Lecktest robust gegen Ladeströme: Grenze 20 nA (vorher 2 nA), Strom über der Grenze wird bis 10 s nachgemessen, nur bleibender Strom = Leck | `session.py` (`gate_currents_settled`), `bringup.py` (A2) | fertig, mit nachgebautem abklingendem Strom getestet | Fridge-Lecktest 09.12.: alle Gates bis ~2 nA, mit V ansteigend |
| Knopf „All gates to 0 V“ im Steuerfenster (mit Rückfrage; während einer Operation: STOP, dann Rampe); STOP greift jetzt auch innerhalb einer Rampe | `ui.py`, `session.py` | fertig, getestet (offscreen) | – |
| STOP fährt alle Gates auf 0 V (gerampt, ohne weitere Rückfrage, `STOP_TO_ZERO`); danach sind bis zur nächsten Zelle keine Gate-Änderungen möglich | `ui.py`, `safety.py` (`preapproved`), `session.py` | fertig, getestet (offscreen, 8 Fälle) | Wunsch: bei STOP immer alles auf 0 V |
| Ende (Zelle Z, Ende von check_setup): Gates auf 0 V gerampt, MFLI aus, alle 24 Leitungen am QSwitch geerdet (erst Masse-Relais schließen, dann QDAC/MFLI öffnen, zurückgelesen), Instrumente geschlossen | `session.py` (`ground_all`), `hardware_dc.py` (`shutdown`), `check_setup.py` | fertig, nachgebaute Treiber | Probe soll beim Abstecken nicht beschädigt werden |
| Rauschen der Gate-Ströme bei 0 V: alle Gate-Leitungen gleichzeitig (ein QDAC-Trigger, 4000 x 1 ms), Spektren (Welch), 50 Hz, Korrelationen zwischen Leitungen (gegenläufig = Strom von einer Leitung in die andere) | `noise.py`, `hardware_dc.py` (`record_line_currents`), `check_setup.py` Zelle 3b | fertig, nachgebauter QDAC | 17022_2_A2 Setup-Check 11.12.: UJ +114 nA / UB2 −111 nA, DS2 +232 nA bei 0 V |
| Diagnose 17022_2_A2: Widerstand jeder Gate-Leitung (einzeln 0,1…10 mV, Partner über Gegenströme, Rest nach Masse); UJ, UB2, SD per `fixed_zero` auf 0 V gesperrt | `diag_022_2_A2.py`, `hardware_dc.py` (`Wiring.fixed_zero`, `DCGates.set`) | fertig, nachgebaute Treiber | Setup-Check 11.12.: UJ +104 µA, UB2 −88 µA, DS2 +134 µA bei 0 V (großer Bereich); UO1, DO1 offen, nur UO2–DO2 leitet |
| DS1-Test 17022_2_A2: SD nur über DS1 (DS2 am QSwitch geerdet), Sweep 0 → 1 V → 0 gegen den Strom UO2 → DO2 (einziges leitendes Ohmic-Paar, `cross_pair`); UJ, UB2 bleiben gesperrt | `diag_ds1_022_2_A2.py`, `config.py`, `hardware_dc.py` (`Wiring.cross_pair`) | fertig, nachgebaute Treiber | Diagnose 11.12.: DS2 ≈ 50 Ω nach Masse, DS1 isoliert |
| Leitwert-Matrix aller 24 Leitungen: alle Leitungen (auch Ohmics, ungenutzte) am QDAC bei 0 V, jede einzeln ±0,1…10 mV, I-V beider Polaritäten (linear / nichtlinear / nur eine Polarität), Partner aus beiden Richtungen, Rest = Masse | `diag_lines.py`, `hardware_dc.py` (`all_lines_to_qdac`, `restore_relays`) | fertig, nachgebaute Treiber (3 Rausch-Seeds, keine Fehlalarme) | Partnersuche für DS2 (Masse oder Ohmic?) |
| Ohmic-Suche (Bondmap-Prüfung): MFLI-Ausgang auf jedem eingetragenen Ohmic, Eingang nacheinander auf jeder anderen Leitung; In-Phase-Strom = Kontakt zum Lochgas; Durchgang 2: alle Kandidaten gegeneinander | `diag_ohmics.py`, `hardware_dc.py` (`connect_mfli_lines`) | fertig, nachgebaute Treiber (vertauschter Ohmic wird erkannt) | UO1, DO1 offen: liegen die Ohmics auf anderen Pins? |
| Gate-Ströme aller Gates an jedem Messpunkt mitgespeichert (`I_gate_<Gate>`, minus Offset bei 0 V), auch im Lecktest; QDAC liest alle Kanäle mit einer Abfrage | `data.py`, `session.py` (`gate_currents_now`), `hardware_dc.py` (`read_line_currents`) | fertig, Simulation + nachgebaute Treiber | Leckströme sollen im Nachhinein erkennbar sein |
| Auslesen austauschbar (später RF) | `instruments.py` (GateSource / Readout) | fertig | – |
| Messdaten für Qimchi: jeder Scan und jede Live-Kurve als Zarr-Datensatz (Layout wie qanary), live über qimchi-connect | `ge_autotuning/data.py` | fertig, Dateien in der Simulation getestet; Live-Panel ungetestet (braucht Python ≥ 3.13) | Qimchi-Doku „custom datasets“ / „live measurements“ |

## Offene Fragen & nächste Schritte

- Im Fridge ist IHPCVD11030 A3 (nicht 022_2_A2), always-on (leitet bei 0 V). Screening-Vorschlag und Turn-on-Erwartung stammen von 022_2_A2 bei 4 K.
- Fridge-Werte: COM-Ports, MFLI-Seriennummer, Breakouts; `CURRENT_SIGN` aus dem Setup-Check.
- Lochgase der beiden Rails bei Screening = 0 V verbunden: ja (11030_A3, Setup-Check 09.12.: alle 6 Ohmic-Paare ~16 nA bei 100 uV, auch u–d). Trennt SM = +0,4 V die Rails? Noch zu prüfen.
- Gatestrom im Lecktest steigt bei allen Gates ~linear mit V (~1 nA/V): Messoffset des QDAC oder Isolationswiderstand der Leitungen/Filter (~1 GOhm)? Vergleich mit einer offenen Leitung.
- RF-Auslese als neue Readout-Klasse.
| 2026-12-13 | diag_swap.py: tests a suspected bond-map swap (default pin 22 = UO1, pin 17 = DB1 on 17022 2_A2). An ohmic is connected to the hole gas: DC with all lines on the QDAC (suspect stepped to 10 mV: does its current arrive at the working ohmics UO2/DO2? reverse: UO2/DO2 stepped by 0.2 mV), plus MFLI suspect<->UO2/DO2 at 100 uV and 1 mV. Verdict needs 2 of 3 tests. A gate cannot be proven this way (gate = open line). Hint: the 975 kOhm "DB1 leak to ground" of the resistance test was measured with the ohmics grounded, so a 1 MOhm ohmic contact would look exactly like that. |
