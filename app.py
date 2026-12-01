from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


st.set_page_config(
    page_title="Bolzplatzradar",
    page_icon="⚽",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"
IMAGE_SIZE = 224


PLACES = [
    {
        "name": "Bolzplatz am Gleisdreieck",
        "area": "Kreuzberg",
        "surface": "Kunstrasen",
        "facilities": "Beleuchtung",
        "players": 8,
        "distance": 0.35,
        "updated": "vor 12 Min.",
        "note": "Gut, wenn du Mitspieler suchst",
        "image": (
            "https://images.unsplash.com/photo-1522778119026-d647f0596c20"
            "?auto=format&fit=crop&w=1000&q=80"
        ),
    },
    {
        "name": "Kreuzberger Kiezplatz",
        "area": "Kreuzberg",
        "surface": "Asphalt",
        "facilities": "Tore",
        "players": 4,
        "distance": 0.60,
        "updated": "vor 12 Min.",
        "note": "Mittlere Auslastung",
        "image": (
            "https://images.unsplash.com/photo-1459865264687-595d652de67e"
            "?auto=format&fit=crop&w=1000&q=80"
        ),
    },
    {
        "name": "Sportplatz im Viktoriapark",
        "area": "Kreuzberg",
        "surface": "Rasen",
        "facilities": "Beleuchtung, Tore",
        "players": 1,
        "distance": 0.90,
        "updated": "vor 12 Min.",
        "note": "Viel freie Fläche",
        "image": (
            "https://images.unsplash.com/photo-1518604666860-9ed391f76460"
            "?auto=format&fit=crop&w=1000&q=80"
        ),
    },
]


# Layout und Farben
st.markdown(
    """
    <style>
    /* Streamlit-Kopfbereich und Toolbar ausblenden */
    header[data-testid="stHeader"] {
        display: none;
    }

    div[data-testid="stToolbar"] {
        display: none;
    }

    div[data-testid="stDecoration"] {
        display: none;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    .stApp {
        background: #f6f7f8;
        color: #172033;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #111827;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: white;
        border: 1px solid #e6e8eb;
        border-radius: 16px;
        box-shadow: 0 3px 12px rgba(17, 24, 39, 0.06);
    }

    div[data-testid="stImage"] img {
        border-radius: 12px;
        object-fit: cover;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        font-weight: 800;
        font-size: 2rem;
        color: #111827;
    }

    .brand-icon {
        background: #13845f;
        color: white;
        border-radius: 8px;
        padding: 6px 10px;
        line-height: 1;
    }

    .subtitle {
        color: #4b5563;
        font-size: 1.05rem;
        margin-top: 8px;
        margin-bottom: 18px;
    }

    .map-card-title {
        font-weight: 700;
        font-size: 1.2rem;
        margin-bottom: 10px;
    }

    .map-legend {
        display: flex;
        justify-content: space-between;
        padding: 5px 0;
        color: #303846;
    }

    .legend-dot {
        display: inline-block;
        width: 13px;
        height: 13px;
        border-radius: 50%;
        margin-right: 8px;
    }

    .map-note {
        color: #667085;
        font-size: 0.9rem;
        line-height: 1.4;
        margin-top: 16px;
    }

    .occupancy {
        display: inline-block;
        border: 1px solid;
        border-radius: 20px;
        padding: 5px 12px;
        font-weight: 700;
        white-space: nowrap;
    }

    .bars {
        display: flex;
        gap: 5px;
        margin: 14px 0;
    }

    .bar {
        height: 14px;
        flex: 1;
        border-radius: 6px;
        background: #e7e9ec;
    }

    .place-note {
        font-weight: 600;
        margin: 6px 0 16px;
    }

    .meta {
        color: #4b5563;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Lädt keras_model.h5 aus dem Hauptverzeichnis."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modell nicht gefunden: {MODEL_PATH}. "
            "Lege keras_model.h5 neben app.py ab."
        )

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def load_labels():
    """Lädt die Klassen aus labels.txt, eine Klasse pro Zeile."""
    if not LABELS_PATH.exists():
        return ["Leer", "Wenig", "Mittel", "Voll"]

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = [line.strip() for line in file if line.strip()]

    return labels or ["Leer", "Wenig", "Mittel", "Voll"]


def predict_occupancy(image, model, labels):
    """Klassifiziert ein Foto mit dem geladenen Modell."""
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = np.asarray(
        model.predict(image_array, verbose=0)
    ).reshape(-1)

    if len(prediction) != len(labels):
        raise ValueError(
            f"Das Modell gibt {len(prediction)} Werte aus, "
            f"aber labels.txt enthält {len(labels)} Klassen."
        )

    class_index = int(np.argmax(prediction))
    return labels[class_index], float(prediction[class_index])


def occupancy_from_players(players):
    """Ordnet die Beispieldaten einer Auslastungsklasse zu."""
    if players <= 2:
        return "Leer"
    if players <= 3:
        return "Wenig"
    if players <= 6:
        return "Mittel"
    return "Voll"


def occupancy_style(label):
    """Liefert Text- und Hintergrundfarbe für eine Auslastungsklasse."""
    return {
        "Leer": ("#188347", "#dff3e7"),
        "Wenig": ("#70a943", "#eef6e8"),
        "Mittel": ("#d18b00", "#fff5d9"),
        "Voll": ("#c83d3d", "#fde8e8"),
    }.get(label, ("#667085", "#f0f1f2"))


def occupancy_bars(players):
    """Erstellt die farbigen Auslastungsbalken."""
    filled = min(max(players, 1), 9)
    color, _ = occupancy_style(occupancy_from_players(players))

    bars = "".join(
        (
            "<span class='bar' "
            f"style='background:{color if index < filled else '#e7e9ec'}'>"
            "</span>"
        )
        for index in range(9)
    )

    return f"<div class='bars'>{bars}</div>"


# Modell beim Start laden.
try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)


# Kopfbereich
header_left, header_location, header_upload = st.columns([5, 2, 1.5])

with header_left:
    st.markdown(
        """
        <div class="brand">
          <span class="brand-icon">⚽</span>
          <span>Bolzplatzradar</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_location:
    selected_area = st.selectbox(
        "Standort",
        ["Berlin, Kreuzberg", "Berlin, Friedrichshain"],
        label_visibility="collapsed",
    )

with header_upload:
    uploaded_photo = st.file_uploader(
        "Foto hochladen",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="place_photo",
    )

st.markdown(
    '<div class="subtitle">'
    "Finde den passenden Bolzplatz – voll für Mitspieler oder frei für Platz."
    "</div>",
    unsafe_allow_html=True,
)


# Modellstatus anzeigen
if model is None:
    st.warning(
        "Das KI-Modell ist gerade nicht verfügbar. "
        "Prüfe, ob keras_model.h5 im Projekt-Hauptverzeichnis liegt."
    )

    with st.expander("Technische Information"):
        st.code(model_error or "Unbekannter Fehler")


# Foto-Vorschau und Modellvorhersage
if uploaded_photo is not None:
    try:
        photo = Image.open(uploaded_photo).convert("RGB")
        st.image(photo, caption="Ausgewähltes Foto", width=350)

        if model is not None and st.button("Auslastung schätzen"):
            prediction_label, confidence = predict_occupancy(
                photo,
                model,
                load_labels(),
            )

            st.success(
                f"Geschätzte Auslastung: {prediction_label} "
                f"(Modell-Konfidenz: {confidence:.0%})"
            )
    except Exception as exc:
        st.error(f"Das Foto konnte nicht ausgewertet werden: {exc}")


# Filterleiste
filter_cols = st.columns([1, 1, 1, 1.5, 1, 1])

with filter_cols[0]:
    fullness_filter = st.selectbox(
        "Fülle",
        ["Alle", "Leer", "Wenig", "Mittel", "Voll"],
    )

with filter_cols[1]:
    surface_filter = st.selectbox(
        "Untergrund",
        ["Alle"] + sorted({place["surface"] for place in PLACES}),
    )

with filter_cols[2]:
    facility_filter = st.selectbox(
        "Ausstattung",
        ["Alle", "Beleuchtung", "Tore"],
    )

with filter_cols[3]:
    sort_option = st.selectbox(
        "Sortieren",
        [
            "Empfehlung",
            "Am wenigsten besucht",
            "Am meisten besucht",
            "Entfernung",
        ],
    )

with filter_cols[4]:
    view_mode = st.radio(
        "Ansicht",
        ["Karte", "Liste"],
        horizontal=True,
        label_visibility="collapsed",
    )


# Plätze filtern
filtered_places = []

for place in PLACES:
    level = occupancy_from_players(place["players"])

    if fullness_filter != "Alle" and level != fullness_filter:
        continue

    if surface_filter != "Alle" and place["surface"] != surface_filter:
        continue

    if facility_filter != "Alle" and facility_filter not in place["facilities"]:
        continue

    if (
        selected_area.endswith("Friedrichshain")
        and place["area"] != "Friedrichshain"
    ):
        continue

    filtered_places.append(place)


# Plätze sortieren
if sort_option == "Am wenigsten besucht":
    filtered_places.sort(key=lambda place: place["players"])
elif sort_option == "Am meisten besucht":
    filtered_places.sort(key=lambda place: place["players"], reverse=True)
elif sort_option == "Entfernung":
    filtered_places.sort(key=lambda place: place["distance"])


# Hauptbereich: Kartenskizze links, Platzliste rechts
map_col, places_col = st.columns([1, 3.4], gap="medium")


with map_col:
    with st.container(border=True):
        st.markdown(
            '<div class="map-card-title">Karte</div>',
            unsafe_allow_html=True,
        )

        # Schematische Demo-Karte; keine Live-Karte.
        st.markdown(
            """
            <svg viewBox="0 0 320 300" width="100%"
                 aria-label="Schematische Karte von Kreuzberg">
              <rect width="320" height="300" fill="#eef1ed"/>
              <path d="M-10 70 C70 30 120 110 190 65 S290 40 340 80"
                    fill="none" stroke="#d4d9d4" stroke-width="18"/>
              <path d="M-20 180 C60 130 120 220 200 165 S290 160 340 200"
                    fill="none" stroke="#d4d9d4" stroke-width="14"/>
              <path d="M70 0 C110 65 80 125 120 180 S150 245 150 320"
                    fill="none" stroke="#ffffff" stroke-width="9"/>
              <path d="M250 0 C210 60 260 110 220 160 S210 240 250 310"
                    fill="none" stroke="#ffffff" stroke-width="8"/>
              <text x="115" y="145" font-size="19" fill="#68736d"
                    font-family="Arial">KREUZBERG</text>
              <text x="90" y="270" font-size="13" fill="#68736d"
                    font-family="Arial">Tempelhofer Feld</text>
              <circle cx="75" cy="100" r="12" fill="#cf3e44"/>
              <circle cx="220" cy="180" r="12" fill="#e3a51d"/>
              <circle cx="120" cy="220" r="12" fill="#33985d"/>
            </svg>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Fülle (Demo)")

        st.markdown(
            """
            <div class="map-legend">
              <span>
                <i class="legend-dot" style="background:#cf3e44"></i>Voll
              </span>
              <span>7–10 Spieler</span>
            </div>
            <div class="map-legend">
              <span>
                <i class="legend-dot" style="background:#e3a51d"></i>Mittel
              </span>
              <span>3–6 Spieler</span>
            </div>
            <div class="map-legend">
              <span>
                <i class="legend-dot" style="background:#33985d"></i>Leer
              </span>
              <span>0–2 Spieler</span>
            </div>
            <div class="map-note">
              Die Auslastung und Kartenmarkierungen sind Beispieldaten,
              keine Live-Community-Meldungen.
            </div>
            """,
            unsafe_allow_html=True,
        )


with places_col:
    if not filtered_places:
        st.info("Keine Plätze gefunden. Ändere deine Filter.")

    else:
        for place in filtered_places:
            level = occupancy_from_players(place["players"])
            color, background = occupancy_style(level)

            if view_mode == "Liste":
                with st.container(border=True):
                    st.markdown(f"### {place['name']}")
                    st.write(
                        f"{place['area']} · {place['surface']} · "
                        f"{place['facilities']}"
                    )
                    st.write(
                        f"{level} · {place['players']} Spieler · "
                        f"{place['distance'] * 1000:.0f} m entfernt"
                    )

                    with st.expander("Details"):
                        st.write(f"Auslastung: {level}")
                        st.write(f"Untergrund: {place['surface']}")
                        st.write(f"Ausstattung: {place['facilities']}")
                        st.write(f"Zuletzt aktualisiert {place['updated']}")

                continue

            with st.container(border=True):
                image_col, info_col = st.columns([1.05, 2])

                with image_col:
                    st.image(place["image"], use_container_width=True)
                    st.caption("📷 Community-Foto")

                with info_col:
                    title_col, badge_col = st.columns([3, 1.5])

                    with title_col:
                        st.markdown(f"### {place['name']}")
                        st.markdown(f"📍 {place['area']}")

                    with badge_col:
                        st.markdown(
                            f"""
                            <div style="text-align:right">
                              <span class="occupancy"
                                style="color:{color};
                                       background:{background};
                                       border-color:{color}">
                                👥 {level} · {place['players']} Spieler
                              </span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        occupancy_bars(place["players"]),
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f"""
                        <div class="place-note" style="color:{color}">
                          ● {place['note']}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    meta_col1, meta_col2 = st.columns([1, 2])

                    with meta_col1:
                        st.markdown(
                            f"""
                            <span class="meta">
                              🚶 {place['distance'] * 1000:.0f} m entfernt
                            </span>
                            """,
                            unsafe_allow_html=True,
                        )

                    with meta_col2:
                        st.markdown(
                            f"""
                            <span class="meta">
                              🕒 Zuletzt aktualisiert {place['updated']}
                              · Demodaten
                            </span>
                            """,
                            unsafe_allow_html=True,
                        )

                    with st.expander("Details"):
                        st.write(f"Untergrund: {place['surface']}")
                        st.write(f"Ausstattung: {place['facilities']}")
                        st.write(f"Auslastung: {level}")
