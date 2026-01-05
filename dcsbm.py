import numpy as np

class DCSBM_Inference:
    """
    Degree-Corrected Stochastic Blockmodel Inference.
    Optimized implementation using local updates and MDL model selection.
    Both for finding the best K (number of communities), or provided K by the user.
    """
    def __init__(self, G, num_communities=None):
        self.G = G
        self.n = len(G.nodes)
        self.nodes = list(G.nodes)
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}

        # we convert to adjacency list (list of lists) for fast neighbor iteration (dealing with NetworkX can be slow)
        self.adj_list = [[] for _ in range(self.n)]
        for u, v in G.edges():
            u_idx, v_idx = self.node_to_idx[u], self.node_to_idx[v]
            self.adj_list[u_idx].append(v_idx)
            self.adj_list[v_idx].append(u_idx) # undirected graph

        self.degrees = np.array([len(self.adj_list[i]) for i in range(self.n)])
        self.num_edges = G.number_of_edges()

        # if K is provided, set it. If None, it will be determined in fit()
        self.K = num_communities
        self.partition = None

        self.m_rs = None # edge count matrix (K x K size)
        self.kappa = None # degree sum vector (K size)

    def compute_sufficient_statistics(self, partition, K):
        """
        Computes m_rs and kappa from scratch. Used only at initialization.
        """
        m_rs = np.zeros((K, K))
        kappa = np.zeros(K)

        # compute kappa directly from degrees
        for i in range(self.n):
            g = partition[i]
            kappa[g] += self.degrees[i]

        # Compute m_rs by iterating edges
        for u_idx in range(self.n):
            u_comm = partition[u_idx]
            for v_idx in self.adj_list[u_idx]:
                v_comm = partition[v_idx]
                m_rs[u_comm, v_comm] += 1

        return m_rs, kappa

    def calculate_objective_from_stats(self, m_rs, kappa):
        """
        Calculates Log-Likelihood using the pre-computed matrices. The equation is sum m_rs * log(m_rs / (kappa_r * kappa_s))
        """
        # m_rs can't be 0 (0 log 0 situation)
        mask = m_rs > 0

        denom = np.outer(kappa, kappa) # outer product: kappa.reshape(-1,1) @ kappa.reshape(1,-1)
        valid_denom = denom > 0 # we don't wanna have zero in denominator
        combined_mask = mask & valid_denom

        term = np.zeros_like(m_rs)
        term[combined_mask] = m_rs[combined_mask] * np.log(m_rs[combined_mask] / denom[combined_mask])

        return np.sum(term)

    def optimize_fixed_k(self, K, max_iter=100):
        """
        Optimized Greedy Heuristic for a fixed K. Uses Delta-like updates: updates sufficient statistics instead of full re-read.
        """
        # random init
        np.random.seed(42)
        partition = np.random.randint(0, K, self.n)

        # initial statistics
        m_rs, kappa = self.compute_sufficient_statistics(partition, K)
        current_L = self.calculate_objective_from_stats(m_rs, kappa)

        print(f"  [K={K}] Initial L: {current_L:.2f}")


        for iteration in range(max_iter):
            moves_count = 0

            # randomize visit order
            nodes_order = np.random.permutation(self.n)

            for node_idx in nodes_order:
                old_comm = partition[node_idx]
                degree_u = self.degrees[node_idx]

                # we find neighbors' communities. we need a vector k_i_t: edges from node i to group t
                k_i_t = np.zeros(K)
                neighbors = self.adj_list[node_idx]
                for neigh_idx in neighbors:
                    neigh_comm = partition[neigh_idx]
                    k_i_t[neigh_comm] += 1

                for new_comm in range(K):
                    if new_comm == old_comm:
                        continue

                    m_trial = m_rs.copy()
                    kappa_trial = kappa.copy()

                    # remove from old
                    kappa_trial[old_comm] -= degree_u
                    m_trial[old_comm, :] -= k_i_t
                    m_trial[:, old_comm] -= k_i_t

                    # add to new
                    kappa_trial[new_comm] += degree_u
                    m_trial[new_comm, :] += k_i_t
                    m_trial[:, new_comm] += k_i_t

                    # calculate L on trial matrix
                    trial_L = self.calculate_objective_from_stats(m_trial, kappa_trial)

                    if trial_L > current_L:
                        current_L = trial_L
                        best_comm = new_comm
                        # Update the "real" stats to match the best move immediately
                        m_rs = m_trial
                        kappa = kappa_trial
                        partition[node_idx] = best_comm
                        moves_count += 1
                        break

            if moves_count == 0:
                break

        return partition, current_L

    def fit(self, max_iter=30):
        """
        Fits the model. If self.K is set, runs for that K. If self.K is None, runs MDL optimization loop.
        """
        if self.K is not None:
            # fixed K Mode
            print(f"Fitting DCSBM for fixed K={self.K}.")
            self.partition, l_score = self.optimize_fixed_k(self.K, max_iter)
            self.m_rs, self.kappa = self.compute_sufficient_statistics(self.partition, self.K)
            return self.get_partition_map()
        else:
            # auto K Mode
            print("K is not specified. Running MDL optimization to find optimal community count.")
            return self.find_optimal_k(max_iter)

    def find_optimal_k(self, max_iter):
        """
        Loops through K values and minimize MDL.
        """
        k_max = int(np.floor(np.sqrt(self.n))) + 2
        k_min = 1

        print(f"Search range: {k_min} to {k_max}")

        results = []
        best_mdl = np.inf

        for k in range(k_min, k_max + 1):
            partition, likelihood = self.optimize_fixed_k(k, max_iter)

            mdl = self.calculate_mdl(k, likelihood, self.num_edges, self.n)
            print(f"  Using K={k} | L={likelihood:.2f} | MDL={mdl:.2f}")

            results.append((k, mdl, partition, likelihood))

            if mdl < best_mdl:
                best_mdl = mdl
            elif mdl > best_mdl + abs(best_mdl)*0.1: # if it gets significantly worse
                print("MDL worsening. Stopping early.")
                break

        # we select best
        results.sort(key=lambda x: x[1])
        best_k, best_mdl_score, best_partition, best_l = results[0]

        print(f"Optimal K found: {best_k}")

        # save
        self.K = best_k
        self.partition = best_partition
        self.m_rs, self.kappa = self.compute_sufficient_statistics(self.partition, self.K)

        return self.get_partition_map()

    @staticmethod
    def calculate_mdl(K, likelihood, M, N):
        """
        MDL = -L + Edge Matrix Cost + Partition Cost, where
        Edge Matrix Cost: (K(K+1)/2) * log(M)     (we use K(K+1)/2 because the matrix is symmetric (undirected graph)).
        Partition Cost: N * log(K)     (to identify which group each node belongs to).
        """
        num_matrix_params = 0.5 * K * (K + 1)

        model_cost_matrix = num_matrix_params * np.log(M)
        model_cost_partition = N * np.log(K)

        return -likelihood + model_cost_matrix + model_cost_partition

    def get_partition_map(self):
        return {self.nodes[i]: self.partition[i] for i in range(self.n)}