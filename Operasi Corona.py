import networkx as nx
import numpy as np
from ortools.sat.python import cp_model


# ============================================================
# GRAF PATH P_m
# ============================================================
def path_graph(m):
    """
    Graf path P_m : x_1 - x_2 - ... - x_m

    Jumlah vertex : m
    Jumlah edge   : m - 1
    """
    if m < 2:
        raise ValueError("Graf path P_m pada korona ini membutuhkan m >= 2.")

    G = nx.Graph()
    G.add_nodes_from(f"x{i}" for i in range(1, m + 1))
    G.add_edges_from((f"x{i}", f"x{i+1}") for i in range(1, m))

    return G


# ============================================================
# GRAF HIBISCUS Hf^n
# ============================================================
def hibiscus_graph(n):
    """
    Graf dutch windmill C_4^n berpusat di u0, ditambah n daun.

    Untuk setiap j = 1, ..., n:
        - cycle C_4 : u0 - v1_j - u_j - v2_j - u0
        - daun      : w_j - u0

    Jumlah vertex : 4n + 1
    Jumlah edge   : 5n
    """
    if n < 1:
        raise ValueError("Graf hibiscus Hf^n didefinisikan untuk n >= 1.")

    G = nx.Graph()
    G.add_node("u0")

    for j in range(1, n + 1):
        v1, v2, u, w = f"v1_{j}", f"v2_{j}", f"u{j}", f"w{j}"
        G.add_nodes_from([v1, v2, u, w])
        G.add_edges_from([("u0", v1), (v1, u), (u, v2), (v2, "u0"), ("u0", w)])

    return G


# ============================================================
# GRAF KORONA P_m ⊙ Hf^n
# ============================================================
def corona_graph(G, H):
    """
    Korona G ⊙ H : satu graf G dan |V(G)| salinan H.
    Vertex ke-i dari G dihubungkan ke SEMUA vertex salinan H ke-i.

    Nama vertex salinan H ke-i diberi awalan "i:",
    misalnya "2:v1_3" = v^1 pada salinan ke-2, cycle ke-3.
    """
    C = nx.Graph()
    C.add_nodes_from(G.nodes())
    C.add_edges_from(G.edges())

    for i, x in enumerate(G.nodes(), start=1):
        C.add_nodes_from(f"{i}:{h}" for h in H.nodes())
        C.add_edges_from((f"{i}:{a}", f"{i}:{b}") for a, b in H.edges())
        C.add_edges_from((x, f"{i}:{h}") for h in H.nodes())

    return C


# ============================================================
# DISTANCE MATRIX
# ============================================================
def distance_matrix(G):
    V = list(G.nodes())
    d = dict(nx.all_pairs_shortest_path_length(G))
    D = np.array([[d[u][v] for v in V] for u in V], dtype=int)
    return V, D


# ============================================================
# HIMPUNAN PEMBEDA
# ============================================================
def distinguishing_sets(D):
    """
    Himpunan pembeda (unik) untuk setiap pasangan u != v.
    """
    n = len(D)
    sets = set()

    for i in range(n):
        for j in range(i + 1, n):
            sets.add(tuple(np.where(D[i] != D[j])[0].tolist()))

    return sets


# ============================================================
# DIMENSI k-METRIK (CP-SAT OR-TOOLS)
# ============================================================
def metric_dimension_k(V, sets, k):
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(len(V))]

    model.Minimize(sum(x))

    for idx in sets:
        model.Add(sum(x[s] for s in idx) >= k)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 8
    solver.parameters.max_time_in_seconds = 3600

    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None, "TIDAK ADA SOLUSI / BELUM DITEMUKAN"

    basis = [V[i] for i in range(len(V)) if solver.Value(x[i])]

    status_name = (
        "OPTIMAL" if status == cp_model.OPTIMAL
        else "FEASIBLE (belum terbukti optimal)"
    )

    return len(basis), basis, status_name


# ============================================================
# PROSES
# ============================================================
if __name__ == "__main__":

    m = 2   # banyak vertex path, m >= 2
    n = 2   # banyak cycle C_4 pada hibiscus, n >= 1

    G = corona_graph(path_graph(m), hibiscus_graph(n))

    print(f"P_{m} ⊙ Hf^{n} : {G.number_of_nodes()} vertex, "
          f"{G.number_of_edges()} edge")
    print("Graf terhubung =", nx.is_connected(G))

    V, D = distance_matrix(G)
    sets = distinguishing_sets(D)

    # k terbesar sehingga graf masih k-metrik dimensional
    k = min(len(s) for s in sets)
    print("Nilai k =", k)
    print("Jumlah kendala unik =", len(sets))

    dim, basis, status_name = metric_dimension_k(V, sets, k)
    print(f"dim_{k} = {dim}")
    print("Basis =", basis)
    print("Status solver =", status_name)