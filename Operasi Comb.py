
import networkx as nx
import numpy as np
from ortools.sat.python import cp_model


# ============================================================
# 1. GRAF CYCLE COMB HIBISCUS C_m ▷ Hf^n
# ============================================================
def cycle_comb_hibiscus_graph(m, n):
    """
    Graf cycle comb hibiscus C_m ▷ Hf^n.

    C_m:
        u_(1,0) - u_(2,0) - ... - u_(m,0) - u_(1,0)

    Untuk setiap i = 1, ..., m:
        - Dibentuk satu salinan graf hibiscus Hf^n.
        - Titik pusat u_(i,0) menjadi titik yang diidentifikasi
          dengan titik ke-i pada graf cycle C_m.

    Untuk setiap j = 1, ..., n:
        - Siklus C4:
          u_(i,0) - v1_(i,j) - u_(i,j)
                    - v2_(i,j) - u_(i,0)

        - Titik pendant:
          u_(i,0) - w_(i,j)

    Jumlah vertex : m(4n + 1)
    Jumlah edge   : m(5n + 1)
    """

    if m < 3:
        raise ValueError("m harus >= 3.")

    if n < 1:
        raise ValueError("n harus >= 1.")

    G = nx.Graph()

    # --------------------------------------------------------
    # Membentuk graf cycle C_m
    # --------------------------------------------------------
    roots = [f"u_{{{i},0}}" for i in range(1, m + 1)]

    G.add_nodes_from(roots)

    for i in range(m):
        G.add_edge(roots[i], roots[(i + 1) % m])

    # --------------------------------------------------------
    # Menambahkan salinan graf hibiscus pada setiap
    # vertex cycle C_m
    # --------------------------------------------------------
    for i in range(1, m + 1):

        root = f"u_{{{i},0}}"

        for j in range(1, n + 1):

            v1 = f"v^1_{{{i},{j}}}"
            v2 = f"v^2_{{{i},{j}}}"
            u = f"u_{{{i},{j}}}"
            w = f"w_{{{i},{j}}}"

            G.add_nodes_from([v1, v2, u, w])

            # Membentuk cycle C4
            G.add_edges_from([
                (root, v1),
                (v1, u),
                (u, v2),
                (v2, root)
            ])

            # Menambahkan vertex pendant
            G.add_edge(root, w)

    return G


# ============================================================
# 2. MATRIKS JARAK
# ============================================================
def distance_matrix(G):
    """
    Menghitung matriks jarak semua pasangan vertex.

    D[i][j] menyatakan jarak terpendek antara
    vertex V[i] dan V[j].
    """

    V = list(G.nodes())

    shortest_paths = dict(
        nx.all_pairs_shortest_path_length(G)
    )

    D = np.array([
        [shortest_paths[u][v] for v in V]
        for u in V
    ], dtype=int)

    return V, D


# ============================================================
# 3. HIMPUNAN PEMBEDA
# ============================================================
def distinguishing_sets(D):
    """
    Mencari himpunan vertex yang membedakan setiap
    pasangan vertex u dan v.

    Vertex s membedakan u dan v apabila:

        d(u,s) != d(v,s)

    Setiap pasangan vertex menghasilkan satu himpunan
    pembeda. Himpunan yang identik disimpan satu kali.
    """

    N = len(D)
    sets = set()

    for i in range(N):

        for j in range(i + 1, N):

            # Indeks vertex yang membedakan pasangan i dan j
            different = tuple(
                np.flatnonzero(D[i] != D[j]).tolist()
            )

            sets.add(different)

    return sorted(sets)


# ============================================================
# 4. DIMENSI k-METRIK MENGGUNAKAN CP-SAT
# ============================================================
def metric_dimension_k(V, sets, k):
    """
    Menentukan dim_k(G) menggunakan Integer Programming.

    Variabel keputusan:

        x_i = 1, jika vertex V[i] dipilih ke dalam basis.
        x_i = 0, jika vertex V[i] tidak dipilih.

    Fungsi tujuan:

        Meminimumkan jumlah seluruh x_i.

    Kendala:

        Untuk setiap pasangan vertex u dan v,
        jumlah vertex basis yang membedakan u dan v
        harus minimal sebanyak k.
    """

    model = cp_model.CpModel()

    N = len(V)

    # Variabel keputusan biner
    x = [
        model.NewBoolVar(f"x_{i}")
        for i in range(N)
    ]

    # --------------------------------------------------------
    # Fungsi tujuan: meminimumkan kardinalitas basis
    # --------------------------------------------------------
    model.Minimize(sum(x))

    # --------------------------------------------------------
    # Kendala k-metrik
    # --------------------------------------------------------
    for idx in sets:

        model.Add(
            sum(x[s] for s in idx) >= k
        )

    # --------------------------------------------------------
    # Menjalankan CP-SAT Solver
    # --------------------------------------------------------
    solver = cp_model.CpSolver()

    solver.parameters.num_search_workers = 8
    solver.parameters.max_time_in_seconds = 3600

    status = solver.Solve(model)

    # --------------------------------------------------------
    # Memeriksa status solusi
    # --------------------------------------------------------
    if status not in (
        cp_model.OPTIMAL,
        cp_model.FEASIBLE
    ):

        return None, None, solver.StatusName(status)

    # Mengambil vertex yang dipilih sebagai basis
    basis = [
        V[i]
        for i in range(N)
        if solver.Value(x[i]) == 1
    ]

    # Status optimalitas
    if status == cp_model.OPTIMAL:
        status_name = "OPTIMAL"
    else:
        status_name = "FEASIBLE (belum terbukti optimal)"

    return len(basis), basis, status_name


# ============================================================
# 5. PROGRAM UTAMA
# ============================================================
if __name__ == "__main__":

    # --------------------------------------------------------
    # Parameter graf
    # --------------------------------------------------------
    m = 3
    n = 1

    # --------------------------------------------------------
    # Membentuk graf cycle comb hibiscus
    # --------------------------------------------------------
    G = cycle_comb_hibiscus_graph(m, n)

    print("=" * 60)
    print("GRAF CYCLE COMB HIBISCUS")
    print("=" * 60)

    print(f"Graf                : C_{m} ▷ Hf^{n}")

    print(f"Jumlah vertex       : {G.number_of_nodes()}")
    print(f"Jumlah edge         : {G.number_of_edges()}")

    print("Graf terhubung      :", nx.is_connected(G))

    # Memeriksa kesesuaian jumlah vertex dan edge
    print("Vertex sesuai rumus :",
          G.number_of_nodes() == m * (4*n + 1))

    print("Edge sesuai rumus   :",
          G.number_of_edges() == m * (5*n + 1))

    # --------------------------------------------------------
    # Menghitung matriks jarak
    # --------------------------------------------------------
    V, D = distance_matrix(G)

    print("\nJumlah vertex pada matriks jarak =", len(V))

    # --------------------------------------------------------
    # Menentukan himpunan pembeda
    # --------------------------------------------------------
    sets = distinguishing_sets(D)

    print("Jumlah kendala unik =", len(sets))

    # --------------------------------------------------------
    # Menentukan nilai k maksimum
    # --------------------------------------------------------
    k = min(len(S) for S in sets)

    print("\nNilai k maksimum =", k)

    # --------------------------------------------------------
    # Menghitung dimensi k-metrik
    # --------------------------------------------------------
    dim, basis, status_name = metric_dimension_k(
        V, sets, k
    )

    print("\n" + "=" * 60)
    print("HASIL PERHITUNGAN DIMENSI k-METRIK")
    print("=" * 60)

    if dim is not None:

        print(f"dim_{k} = {dim}")

        print("\nBasis k-metrik:")

        for vertex in basis:
            print(vertex)

    else:

        print("Solusi belum ditemukan.")

    print("\nStatus Solver =", status_name)

    print("=" * 60)
