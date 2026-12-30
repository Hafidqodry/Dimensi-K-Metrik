import networkx as nx
import numpy as np
from ortools.sat.python import cp_model


# ============================================================
# GRAF HIBISCUS Hf^n
# ============================================================
def hibiscus_graph(n):
    """
    Graf hibiscus Hf^n

    Diperoleh dari graf dutch windmill C_4^n (n salinan cycle C_4
    yang berbagi satu vertex pusat u_0), kemudian ditambahkan
    n vertex daun w_1, ..., w_n yang terhubung ke u_0.

    Untuk setiap i = 1, ..., n:
        - cycle C_4 : u_0 - v_i^1 - u_i - v_i^2 - u_0
        - daun      : w_i - u_0

    Syarat:
        n >= 1

    Jumlah vertex : |V| = 4n + 1
    Jumlah edge   : |E| = 4n (edge cycle) + n (edge daun) = 5n

    Pelabelan vertex (integer):
        u_0     -> 0
        v_i^1   -> 4(i-1) + 1
        v_i^2   -> 4(i-1) + 2
        u_i     -> 4(i-1) + 3
        w_i     -> 4(i-1) + 4
    """

    if n < 1:
        raise ValueError("Graf hibiscus Hf^n didefinisikan untuk n >= 1.")

    G = nx.Graph()

    u0 = 0
    G.add_node(u0)

    for i in range(1, n + 1):

        base = 4 * (i - 1)

        v1 = base + 1
        v2 = base + 2
        u = base + 3
        w = base + 4

        G.add_nodes_from([v1, v2, u, w])

        # cycle C_4 : u_0 - v_i^1 - u_i - v_i^2 - u_0
        G.add_edge(u0, v1)
        G.add_edge(v1, u)
        G.add_edge(u, v2)
        G.add_edge(v2, u0)

        # daun w_i terhubung ke u_0
        G.add_edge(u0, w)

    return G


# ============================================================
# DISTANCE MATRIX
# ============================================================
def distance_matrix(G):

    V = list(G.nodes())

    d = dict(nx.all_pairs_shortest_path_length(G))

    D = np.zeros((len(V), len(V)), dtype=int)

    for i, u in enumerate(V):
        for j, v in enumerate(V):
            D[i, j] = d[u][v]

    return V, D


# ============================================================
# NILAI k
# ============================================================
def graph_k(G):
    """
    k = min |D_G(u,v)| untuk setiap pasangan u != v,
    dengan D_G(u,v) = himpunan vertex yang membedakan u dan v.
    """

    V, D = distance_matrix(G)

    n = len(V)

    minimum = n

    for i in range(n):
        for j in range(i + 1, n):

            beda = np.count_nonzero(D[i] != D[j])

            if beda < minimum:
                minimum = beda

    return minimum


# ============================================================
# DIMENSI k-METRIK (CP-SAT OR-TOOLS)
# ============================================================
def metric_dimension_k(G, k):

    V, D = distance_matrix(G)
    n = len(V)

    model = cp_model.CpModel()

    # variabel biner
    x = [model.NewBoolVar(f"x{i}") for i in range(n)]

    # fungsi tujuan
    model.Minimize(sum(x))

    constraint_set = set()

    print("Membangun kendala...")

    for i in range(n):
        for j in range(i + 1, n):

            idx = tuple(np.where(D[i] != D[j])[0])

            if idx in constraint_set:
                continue

            constraint_set.add(idx)

            model.Add(sum(x[s] for s in idx) >= k)

    print("Jumlah kendala unik =", len(constraint_set))

    solver = cp_model.CpSolver()

    solver.parameters.num_search_workers = 8
    solver.parameters.max_time_in_seconds = 3600

    print("Menyelesaikan model optimasi...")

    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None, "TIDAK ADA SOLUSI"

    basis = [V[i] for i in range(n) if solver.Value(x[i])]

    status_name = (
        "OPTIMAL" if status == cp_model.OPTIMAL
        else "FEASIBLE (belum terbukti optimal)"
    )

    return len(basis), tuple(basis), status_name


# ============================================================
# MASUKAN INPUT
# ============================================================
# Hibiscus Hf^n : n >= 1
n = 3

if n < 1:
    raise ValueError("Input tidak valid: n harus >= 1.")


# ============================================================
# PROSES
# ============================================================
G = hibiscus_graph(n)

print(f"Hf^{n} : {G.number_of_nodes()} vertex, {G.number_of_edges()} edge")
print("Graf terhubung =", nx.is_connected(G))

k = graph_k(G)
print("Nilai k =", k)

dim, basis, status_name = metric_dimension_k(G, k)
print("dim_", k, "=", dim)
print("Basis =", basis)
print("Status solver =", status_name)