import csv
import random

import numpy as np
import networkx as nx


# load the graph from a csv file
def load_graph(path):
    graph = nx.Graph()

    with open(path, "r") as file:
        reader = csv.reader(file)

        for row in reader:
            node1 = int(row[0])
            node2 = int(row[1])

            graph.add_edge(node1, node2)

    return graph


# loads the edges into a normal python list
def load_edges(path):
    edge_list = []

    with open(path, "r") as file:
        reader = csv.reader(file)

        for row in reader:
            u = int(row[0])
            v = int(row[1])

            edge_list.append((u, v))

    return edge_list


# saves the predicted edges into a csv file
def save_pred(edges, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)

        for edge in edges:
            writer.writerow([edge[0], edge[1]])


# split graph into training graph and validation edges
def train_val_split(G, n_val=100, seed=42):
    random.seed(seed)

    all_edges = list(G.edges())
    random.shuffle(all_edges)

    val_edges = all_edges[:n_val]
    train_edges = all_edges[n_val:]

    train_graph = nx.Graph()

    # add all nodes first so we do not lose isolated nodes
    train_graph.add_nodes_from(G.nodes())

    # now add only the training edges
    train_graph.add_edges_from(train_edges)

    return train_graph, val_edges


# get random pairs of nodes that are not connected
def sample_negative_edges(G, n, seed=42):
    random.seed(seed)

    nodes = list(G.nodes())
    negative_edges = set()

    while len(negative_edges) < n:
        u, v = random.sample(nodes, 2)

        # keep the smaller node first so duplicates are avoided
        if u < v:
            edge = (u, v)
        else:
            edge = (v, u)

        if not G.has_edge(u, v):
            negative_edges.add(edge)

    return list(negative_edges)


# make some basic node features
def centralities(G):
    nodes = sorted(G.nodes())

    degrees = []
    clustering_vals = []
    pagerank_vals = []
    triangle_vals = []
    core_vals = []

    pr = nx.pagerank(G)
    triangles = nx.triangles(G)
    cores = nx.core_number(G)

    for node in nodes:
        degrees.append(G.degree(node))
        clustering_vals.append(nx.clustering(G, node))
        pagerank_vals.append(pr[node])
        triangle_vals.append(triangles[node])
        core_vals.append(cores[node])

    # Computing different centrality scores.
    core_vals = np.array(core_vals, dtype=float)
    triangle_vals = np.array(triangle_vals, dtype=float)
    clustering_vals = np.array(clustering_vals, dtype=float)
    degrees = np.array(degrees, dtype=float)
    pagerank_vals = np.array(pagerank_vals, dtype=float)

    # normalise values so large values do not dominate too much
    triangle_vals = normalise(triangle_vals)
    degrees = normalise(degrees)
    core_vals = normalise(core_vals)
    pagerank_vals = normalise(pagerank_vals)

    features = np.column_stack((
        degrees,
        clustering_vals,
        pagerank_vals,
        triangle_vals,
        core_vals
    ))

    return features


# simple z-score normalisation
def normalise(values):
    mean = values.mean()
    std = values.std()

    return (values - mean) / (std + 0.00000001)


# checks how many of the top predictions are actually real validation edges
def evaluate(ranked_edges, val_pos, top_k=100):
    actual_edges = set()

    for u, v in val_pos:
        if u < v:
            actual_edges.add((u, v))
        else:
            actual_edges.add((v, u))

    predicted_edges = set()

    for u, v in ranked_edges[:top_k]:
        if u < v:
            predicted_edges.add((u, v))
        else:
            predicted_edges.add((v, u))

    correct = predicted_edges.intersection(actual_edges)

    # The number of correctly predicted edges/100. 
    score = len(correct) / top_k

    return score