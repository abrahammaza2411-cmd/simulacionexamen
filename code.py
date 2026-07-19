import math
import random
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# Configuración de la simulación
NUM_CHs = 15  # Número de Cluster Heads
AREA_SIZE = 160  # Dimensión del mapa (160x160 metros)
D0 = 78.7  # Distancia umbral (metros)
RANDOM_SEED = 42  # Semilla para reproducibilidad

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ==========================================
# PASO 1 y 2: Estructura del Grafo y Nodos
# ==========================================
G = nx.DiGraph()

pos_bs = (20, 20)
G.add_node("BS", pos=pos_bs, type="BS", energy=float("inf"))

for i in range(1, NUM_CHs + 1):
    node_id = f"CH_{i}"
    pos_ch = (random.uniform(0, AREA_SIZE), random.uniform(0, AREA_SIZE))
    dist_to_bs = math.dist(pos_ch, pos_bs)
    node_type = "Distant_CH" if dist_to_bs > D0 else "Normal_CH"
    residual_energy = random.uniform(0.5, 2.0)
    G.add_node(
        node_id, pos=pos_ch, type=node_type, energy=residual_energy, d_bs=dist_to_bs
    )

pos = nx.get_node_attributes(G, "pos")

# ==========================================
# PASO 3: Calcular Costo de Enlaces (Pesos)
# ==========================================
nodes = list(G.nodes)
for i in nodes:
    for j in nodes:
        if i == j or i == "BS":
            continue
        d = math.dist(pos[i], pos[j])
        if d <= D0:
            e_ij = d**2
        else:
            e_ij = d**4
        G.add_edge(i, j, weight=e_ij, distance=d)

# ==========================================
# PASO 4: Lógica Multi-Salto (ACO Simplificado)
# ==========================================
def elegir_siguiente_salto(nodo_actual, destino, grafo):
    """Selecciona el siguiente nodo usando una rueda de ruleta basada en la visibilidad eta."""
    vecinos = [
        n for n in grafo.nodes if n != nodo_actual and n != "CH_12"
    ]

    dist_actual_destino = math.dist(pos[nodo_actual], pos[destino])
    vecinos_validos = [
        v for v in vecinos if math.dist(pos[v], pos[destino]) < dist_actual_destino * 1.1
    ]

    if not vecinos_validos:
        return destino

    probabilidades = []
    for v in vecinos_validos:
        e_j = grafo.nodes[v]["energy"]
        e_ij = grafo[nodo_actual][v]["weight"]

        if math.isinf(e_j):
            # La BS tiene energía infinita: si es alcanzable, saltar directo
            return v

        eta = e_j / e_ij
        probabilidades.append(eta)

    sum_prob = sum(probabilidades)
    if sum_prob == 0:
        return destino

    prob_normalizadas = [p / sum_prob for p in probabilidades]
    siguiente = random.choices(vecinos_validos, weights=prob_normalizadas, k=1)[0]
    return siguiente


nodo_origen = max(G.nodes, key=lambda n: G.nodes[n].get("d_bs", 0))
ruta_activa = [nodo_origen]

nodo_actual = nodo_origen
max_saltos = 10
while nodo_actual != "BS" and max_saltos > 0:
    siguiente = elegir_siguiente_salto(nodo_actual, "BS", G)
    ruta_activa.append(siguiente)
    if siguiente == nodo_actual:
        ruta_activa.append("BS")
        break
    nodo_actual = siguiente
    max_saltos -= 1

aristas_ruta = [(ruta_activa[i], ruta_activa[i + 1]) for i in range(len(ruta_activa) - 1)]

print(f"Ruta multi-salto generada: {' -> '.join(ruta_activa)}")

# ==========================================
# PASO 5: Visualización del Grafo
# ==========================================
plt.figure(figsize=(10, 9))
ax = plt.gca()

normal_chs = [n for n in G.nodes if G.nodes[n]["type"] == "Normal_CH"]
distant_chs = [n for n in G.nodes if G.nodes[n]["type"] == "Distant_CH"]

nx.draw_networkx_nodes(
    G, pos, nodelist=["BS"], node_shape="d", node_color="red", node_size=400, label="Base Station (BS)"
)
nx.draw_networkx_nodes(
    G, pos, nodelist=normal_chs, node_color="#1f77b4", node_size=250, label="Normal CH (d ≤ 78.7m)"
)
nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=distant_chs,
    node_color="#1f77b4",
    node_size=250,
    edgecolors="black",
    linewidths=1.5,
    margins=0.1,
    label="Distant CH (d > 78.7m)",
)
for patch in ax.collections:
    if patch.get_label() == "Distant CH (d > 78.7m)":
        patch.set_linestyle("--")

nx.draw_networkx_edges(G, pos, alpha=0.05, edge_color="gray", arrows=False)

nx.draw_networkx_edges(
    G,
    pos,
    edgelist=aristas_ruta,
    edge_color="green",
    width=2.5,
    arrowstyle="->",
    arrowsize=20,
    connectionstyle="arc3,rad=0.1",
)

labels = {n: n for n in G.nodes}
nx.draw_networkx_labels(G, pos, labels, font_size=9, font_color="black", verticalalignment="bottom")

etiquetas_aristas = {
    (u, v): f"{G[u][v]['distance']:.1f}m" for u, v in aristas_ruta
}
nx.draw_networkx_edge_labels(
    G, pos, edge_labels=etiquetas_aristas, font_color="green", font_size=8
)

plt.title("Simulación de Topología y Ruta Multi-Salto (Protocolo MH-GEER)", fontsize=12, fontweight="bold")
plt.xlabel("X (Metros)")
plt.ylabel("Y (Metros)")
plt.legend(loc="upper right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.axis("equal")

plt.tight_layout()
plt.savefig("mh_geer_topologia.png", dpi=150)
print("Gráfico guardado correctamente en mh_geer_topologia.png")
plt.show()
