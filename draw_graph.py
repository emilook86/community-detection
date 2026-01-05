import networkx as nx
import matplotlib.pyplot as plt

def draw_colored_graph(G, partition_map):
    """
    Visualizes the graph with nodes colored by community.
    """
    # extract communities for coloring
    communities = list(set(partition_map.values()))
    num_communities = len(communities)

    # generate a color palette
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i) for i in range(num_communities)]

    # maps node to color
    node_colors = []
    for node in G.nodes():
        comm_id = partition_map.get(node)
        color_idx = communities.index(comm_id) # find index of comm_id in unique communities list to pick color
        node_colors.append(colors[color_idx % len(colors)])

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, alpha=0.9)
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_color='white')

    plt.title("Degree-Corrected Stochastic Blockmodel Detection")
    plt.axis('off')
    plt.show()