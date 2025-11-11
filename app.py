import math, heapq, time
from typing import Dict, List, Tuple, Optional
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

# =========================
#  Datos de nodos y aristas
# =========================
CUENCA_NODES: Dict[str, Dict[str, float]] = {
    "Catedral Nueva": {"lat": -2.8975, "lon": -79.005, "descripcion": "Centro histórico de Cuenca"},
    "Parque Calderón": {"lat": -2.89741, "lon": -79.00438, "descripcion": "Corazón de Cuenca"},
    "Puente Roto": {"lat": -2.90423, "lon": -79.00142, "descripcion": "Monumento histórico"},
    "Museo Pumapungo": {"lat": -2.90607, "lon": -78.99681, "descripcion": "Museo de antropología"},
    "Terminal Terrestre": {"lat": -2.89222, "lon": -78.99277, "descripcion": "Terminal de autobuses"},
    "Mirador de Turi": {"lat": -2.92583, "lon": -79.0040, "descripcion": "Mirador con vista panorámica"},
    # --- 10 nuevos puntos de interés ---
    "Parque de la Madre": {"lat": -2.9044, "lon": -79.0029, "descripcion": "Parque urbano y deportivo"},
    "Plaza de las Flores": {"lat": -2.8994, "lon": -79.0047, "descripcion": "Plaza céntrica con floristerías"},
    "Piedra de Agua": {"lat": -2.9430, "lon": -78.9865, "descripcion": "Centro termal y turístico"},
    "Puente del Centenario": {"lat": -2.9025, "lon": -79.0008, "descripcion": "Puente emblemático sobre el río Tomebamba"},
    "Plaza Rotary": {"lat": -2.8972, "lon": -79.0021, "descripcion": "Zona comercial y de restaurantes"},
    "Universidad de Cuenca": {"lat": -2.9023, "lon": -79.0048, "descripcion": "Centro académico de referencia"},
    "Museo de Arte Moderno": {"lat": -2.9020, "lon": -79.0085, "descripcion": "Museo contemporáneo"},
    "Mirador de Bellavista": {"lat": -2.9192, "lon": -78.9895, "descripcion": "Vista panorámica de la ciudad"},
    "Parque El Paraíso": {"lat": -2.8979, "lon": -78.9868, "descripcion": "Parque ecológico amplio"},
    "Río Yanuncay": {"lat": -2.9251, "lon": -79.0131, "descripcion": "Zona recreativa junto al río"},
}

GRAPH_EDGES = {
    "Catedral Nueva": ["Parque Calderón", "Puente Roto", "Museo Pumapungo"],
    "Parque Calderón": ["Catedral Nueva", "Terminal Terrestre", "Puente Roto", "Plaza de las Flores"],
    "Puente Roto": ["Catedral Nueva", "Parque Calderón", "Museo Pumapungo", "Mirador de Turi", "Parque de la Madre"],
    "Museo Pumapungo": ["Catedral Nueva", "Puente Roto", "Terminal Terrestre", "Universidad de Cuenca"],
    "Terminal Terrestre": ["Parque Calderón", "Museo Pumapungo", "Mirador de Turi", "Parque El Paraíso"],
    "Mirador de Turi": ["Puente Roto", "Terminal Terrestre", "Río Yanuncay", "Piedra de Agua"],
    # --- conexiones nuevas ---
    "Parque de la Madre": ["Puente Roto", "Universidad de Cuenca", "Puente del Centenario"],
    "Plaza de las Flores": ["Parque Calderón", "Catedral Nueva", "Museo de Arte Moderno"],
    "Piedra de Agua": ["Mirador de Turi", "Parque El Paraíso", "Mirador de Bellavista"],
    "Puente del Centenario": ["Parque de la Madre", "Puente Roto"],
    "Plaza Rotary": ["Parque Calderón", "Terminal Terrestre"],
    "Universidad de Cuenca": ["Museo Pumapungo", "Parque de la Madre"],
    "Museo de Arte Moderno": ["Plaza de las Flores"],
    "Mirador de Bellavista": ["Parque El Paraíso", "Piedra de Agua"],
    "Parque El Paraíso": ["Terminal Terrestre", "Piedra de Agua", "Mirador de Bellavista"],
    "Río Yanuncay": ["Mirador de Turi", "Parque El Paraíso"],
}

# =========================
#  Distancias
# =========================
def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad)*math.cos(lat2_rad)*math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    return R * c  # km

def euclidean_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.sqrt((lat2 - lat1)**2 + (lon2 - lon1)**2) * 111.0

# =========================
#  Algoritmo A*
# =========================
class AStarPathFinder:
    def __init__(self, nodes: Dict, edges: Dict):
        self.nodes = nodes
        self.edges = edges
        self.explored: List[str] = []
        self.frontier: List[Tuple[float, int, str, List[str], float]] = []

    def heuristic(self, node: str, goal: str) -> float:
        n, g = self.nodes[node], self.nodes[goal]
        return euclidean_distance(n["lat"], n["lon"], g["lat"], g["lon"])

    def get_distance(self, node1: str, node2: str) -> float:
        n1, n2 = self.nodes[node1], self.nodes[node2]
        return haversine_distance(n1["lat"], n1["lon"], n2["lat"], n2["lon"])

    def find_path(self, start: str, goal: str) -> Tuple[Optional[List[str]], float, int]:
        self.explored = []
        self.frontier = []
        counter = 0
        heapq.heappush(self.frontier, (0.0, counter, start, [start], 0.0))
        visited = set()

        while self.frontier:
            f_score, _, current, path, g_score = heapq.heappop(self.frontier)
            if current in visited:
                continue
            visited.add(current)
            self.explored.append(current)

            if current == goal:
                return path, g_score, len(self.explored)

            for neighbor in self.edges.get(current, []):
                if neighbor in visited:
                    continue
                edge_cost = self.get_distance(current, neighbor)
                new_g = g_score + edge_cost
                h = self.heuristic(neighbor, goal)
                counter += 1
                heapq.heappush(self.frontier, (new_g + h, counter, neighbor, path + [neighbor], new_g))

        return None, float("inf"), len(self.explored)

pathfinder = AStarPathFinder(CUENCA_NODES, GRAPH_EDGES)

# ==============================================
#  Helpers para la TABLA "Detalles de la Ruta"
# ==============================================
def build_route_table(path: List[str]) -> pd.DataFrame:
    rows = []
    dist_acum = 0.0
    for i, node in enumerate(path):
        info = CUENCA_NODES[node]
        if i == 0:
            seg = 0.0
        else:
            seg = pathfinder.get_distance(path[i-1], node)
        dist_acum += seg
        rows.append({
            "Paso": i,
            "Ruta": "-" if i == 0 else f"{path[i-1]} → {node}",
            "Lugar": node,
            "Descripcion": info["descripcion"],
            "Lat": round(info["lat"], 6),
            "Lon": round(info["lon"], 6),
            "Distancia Segmento (km)": round(seg, 3),
            "Distancia Acumulada (km)": round(dist_acum, 3),
        })
    return pd.DataFrame(rows)

# =========================
#  UI - STREAMLIT
# =========================
st.set_page_config(page_title="Búsqueda de Rutas Óptimas en Cuenca - A*", layout="wide")

st.sidebar.header("⚙️ Configuración de Búsqueda")
start = st.sidebar.selectbox("Selecciona el punto de **INICIO**", list(CUENCA_NODES.keys()), index=1)
goal  = st.sidebar.selectbox("Selecciona el punto de **DESTINO**", list(CUENCA_NODES.keys()), index=5)
show_unvisited = st.sidebar.checkbox("Mostrar nodos no visitados en el mapa", value=True)

# ------------------------------
# Persistencia del botón (estado)
# ------------------------------
if "run" not in st.session_state:
    st.session_state.run = False

col_btn1, col_btn2 = st.sidebar.columns([1, 1])
with col_btn1:
    if st.button("🔎 Buscar Ruta Óptima", width="stretch"):
        st.session_state.run = True

with col_btn2:
    if st.button("🧹 Limpiar", width="stretch"):
        st.session_state.run = False
        st.rerun()

st.title("🗺️ Búsqueda de Rutas Óptimas en Cuenca - Algoritmo A*")

# ------------------------------
# Ejecución del algoritmo
# ------------------------------
if st.session_state.run:
    if start == goal:
        st.warning("Selecciona un origen y un destino diferentes.")
        st.stop()

    # Tiempo de ejecución
    start_time = time.time()
    path, total_dist, explored = pathfinder.find_path(start, goal)
    exec_time = time.time() - start_time

    if not path:
        st.error("No se encontró una ruta.")
        st.stop()

    st.success("✅ ¡Ruta encontrada!")
    st.info(f"🧩 Ruta: **{start} → {goal}**")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Distancia Total (km)", f"{total_dist:.2f}")
    with m2:
        st.metric("Nodos Explorados", explored)
    with m3:
        st.metric("Tiempo de Ejecución (s)", f"{exec_time:.4f}")

    # -------- Tabla de detalles --------
    st.subheader("📋 Detalles de la Ruta")
    df = build_route_table(path)
    st.dataframe(df, width="stretch", hide_index=True)

    # Botón descargar CSV
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar detalles (CSV)",
        data=csv,
        file_name="detalles_ruta.csv",
        mime="text/csv",
        width="stretch"
    )

    # -------- Mapa --------
    st.subheader("🗺️ Visualización de la Ruta en Mapa")

    lat_center = CUENCA_NODES[start]["lat"]
    lon_center = CUENCA_NODES[start]["lon"]
    m = folium.Map(location=[lat_center, lon_center], zoom_start=13, tiles="cartodbpositron")

    # Marcadores inicio/fin
    folium.Marker([CUENCA_NODES[start]["lat"], CUENCA_NODES[start]["lon"]],
                  tooltip="Inicio", popup=start, icon=folium.Icon(color="green", icon="play")).add_to(m)
    folium.Marker([CUENCA_NODES[goal]["lat"], CUENCA_NODES[goal]["lon"]],
                  tooltip="Destino", popup=goal, icon=folium.Icon(color="red", icon="stop")).add_to(m)

    # Línea de ruta
    coords = [(CUENCA_NODES[n]["lat"], CUENCA_NODES[n]["lon"]) for n in path]
    folium.PolyLine(coords, weight=6, opacity=0.8, color="blue").add_to(m)

    # Nodos intermedios
    for n in path[1:-1]:
        folium.CircleMarker((CUENCA_NODES[n]["lat"], CUENCA_NODES[n]["lon"]),
                            radius=6, popup=n, tooltip=n, fill=True).add_to(m)

    # Nodos no visitados
    if show_unvisited:
        not_in_path = [n for n in CUENCA_NODES.keys() if n not in path]
        for n in not_in_path:
            folium.Marker([CUENCA_NODES[n]["lat"], CUENCA_NODES[n]["lon"]],
                          popup=n, tooltip="Nodo no visitado",
                          icon=folium.Icon(color="gray", icon="info-sign")).add_to(m)

    st_folium(m, width=None, height=500)
