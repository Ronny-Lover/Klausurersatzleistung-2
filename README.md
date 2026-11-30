# ⚽ Bolzplatzradar – selbsttrainiertes Modell

Bolzplatzradar ist eine Streamlit-Demo, mit der Nutzer Beispielplätze filtern und ein Foto zur Einschätzung der Platz-Auslastung hochladen können.

Diese Variante verwendet ein **selbsttrainiertes Keras-Modell**, das mit eigenen Bolzplatzbildern für die vier Auslastungsklassen trainiert wurde.

## Funktionen

- Suche nach Platzname oder Stadtteil
- Filter nach Auslastung und Untergrund
- Sortierung nach Spielerzahl oder Entfernung
- Foto-Upload und Vorhersage mit dem selbsttrainierten Modell
- Beispielkarten mit Platzdaten

> Die Platzliste enthält Demodaten und ist nicht mit einer Live-Datenbank oder Standort-API verbunden.

## Dateien im Repository

Lege die Modell- und Projektdateien direkt ins Hauptverzeichnis:

```text
.
├── app.py
├── keras\_model.h5
├── labels.txt
└── requirements.txt
