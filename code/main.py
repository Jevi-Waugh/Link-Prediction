
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import numpy as np

from torch_geometric.nn import GCNConv, Node2Vec
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling

from utilities import *

# paths
STUDENTID = "4882967"
TRAINING_PATH = "../Data/trainingset.csv"
TEST_PATH = "../Data/testset.csv"
OUTPUT_PATH = f"../{STUDENTID}.csv"
WEIGHTS_PATH = "gcn_weights.pt"

# number of edges to submit
TOP_K = 100

torch.manual_seed(int(STUDENTID))
np.random.seed(int(STUDENTID))


# Method 1: Adamic-Adar
class AdamicAdarModel:
    """AdamicAdarModel scores edges using the Adamic-Adar index."""

    def __init__(self, G):
        self.G = G

    def score_edges(self, edges):
        """This will return the edges sorted by score and highest first."""
        # adamic_adar_index yields (u, v, score) triples for each candidate edge
        scored = [(u, v, p) for u, v, p in nx.adamic_adar_index(self.G, edges)]
        # Sort the scores
        scored.sort(key=lambda x: x[2], reverse=True)
        # Return tup
        return [(u, v) for u, v, _ in scored]


# Method 2: Supervised GCN
class GCNEncoder(nn.Module):
    """GCNEncoder is a three-layer GCN encoder that will create one embedding vector for every node."""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.4):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        # activation and dropout packaged together so forward stays clean
        self.act = nn.Sequential(nn.ReLU(), nn.Dropout(p=dropout))

    def forward(self, x, edge_index):
        # each conv aggregates info from neighbours, act adds non-linearity
        x = self.act(self.conv1(x, edge_index))
        x = self.act(self.conv2(x, edge_index))
        # no activation on the last layer: raw embeddings work better for dot product
        x = self.conv3(x, edge_index)
        return x


class GCNModel:
    """GCNModel implements a supervised link prediction model that makes use of 
        a GCN encoder and dot-product decoder."""

    def __init__(self, in_channels, hidden_channels=128, latent_dim=64,
                 epochs=2000, lr=0.001, dropout=0.4):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.epochs, self.lr = epochs, lr
        self.encoder = GCNEncoder(in_channels, hidden_channels, latent_dim, dropout).to(self.device)
        # relevant after training
        self.z = None  
        # This will map node ids to indices.
        self.node_map_to_idx = {} 

    def _build_data(self, G, feat):
        """Convert a NetworkX graph and feature array into a PyG Data object."""
        nodes = sorted(G.nodes())

        self.node_map_to_idx = {n: i for i, n in enumerate(nodes)}
        x = torch.tensor(feat, dtype=torch.float)

        # GCN needs edges listed in both directions since the graph is undirected
        source, disti = [], []
        for u, v in G.edges():
            ui, vi = self.node_map_to_idx[u], self.node_map_to_idx[v]
            source += [ui, vi]
            disti += [vi, ui]
        e_idx = torch.tensor([source, disti], dtype=torch.long)

        return Data(x=x, edge_index=e_idx, num_nodes=len(nodes))

    def fit(self, G, features, debugmode=False):
        """This will train the encoder with cross entropy loss on real edges compared to sampled fake ones."""
        data = self._build_data(G, features)
        # in case we have access to gpu which is much much faster
        data = data.to(self.device)
        # so we don't double count
        num_edges = data.edge_index.size(1) // 2

        # one direction only — the other direction would just be a duplicate signal
        pos_edge_idx = data.edge_index[:, ::2]

        # weight decay will act as L2 regularisation to keep embeddings from blowing up
        optimiser = torch.optim.Adam(self.encoder.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        # We will iterate through our model for self.epochs iteration
        for epoch in range(1, self.epochs + 1):
            
            # Dropout is acting weird, so we enable this
            self.encoder.train()

            # We lear gradients so it doesn't accumulate
            optimiser.zero_grad()

            z = self.encoder(data.x, data.edge_index)

            # fresh negatives each epoch so the model doesn't memorise specific pairs
            neg_edge_index = negative_sampling(
                edge_index=data.edge_index,
                num_nodes=data.num_nodes,
                num_neg_samples=num_edges,
            ).to(self.device)

            # dot product of embeddings gives a raw score for each edge
            # dim=-1
            NS = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)
            PS = (z[pos_edge_idx[0]] * z[pos_edge_idx[1]]).sum(dim=-1)

            # Will concatenate on shape dimensionality basically
            scores = torch.cat([PS, NS])
            labels = torch.cat([
                torch.ones(PS.size(0)),
                torch.zeros(NS.size(0)),
            ]).to(self.device)

            # Retrieing the loss
            loss = criterion(scores, labels)
            # backward step
            loss.backward()
            # updating step
            optimiser.step()

            if debugmode and epoch % 200 == 0:
                print(f"Epoch {epoch}/{self.epochs}, loss={loss.item():.3f}")

        
        self.encoder.eval()
        with torch.no_grad():
            # store embeddings
            self.z = self.encoder(data.x, data.edge_index)

    def score_edges(self, edges):
        """This will return edges sorted by predicted link probability and highest first."""
        self.encoder.eval()
        scored = []
        with torch.no_grad():
            for u, v in edges:
                ui = self.node_map_to_idx.get(u)
                vi = self.node_map_to_idx.get(v)
                if ui is None or vi is None:
                    scored.append((u, v, 0.0))
                    continue
                # sigmoid turns the dot product into a probability
                score = torch.sigmoid((self.z[ui] * self.z[vi]).sum()).item()
                scored.append((u, v, score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return [(u, v) for u, v, _ in scored]

    def saving_weights(self, path):
        """Saves encoder weights locally."""
        torch.save(self.encoder.state_dict(), path)
        print(f"Weights saved to {path}")

    def loading_weights(self, path, G, features):
        """Load weights and quickly calculates embeddings without training."""
        data = self._build_data(G, features).to(self.device)
        self.encoder.load_state_dict(torch.load(path, map_location=self.device)).eval()
        with torch.no_grad():
            self.z = self.encoder(data.x.to(self.device), data.edge_index.to(self.device))


def main():

    G = load_graph(TRAINING_PATH)
    test_edges = load_edges(TEST_PATH)
    print(f"Training graph: {G.number_of_nodes()} nodes and{G.number_of_edges()} edges")
    print(f"Test edges: {len(test_edges)}")

    # mirror the test set ratio (1:9)
    G_train, VAL_PS = train_val_split(G, n_val=100, seed=int(STUDENTID))
    val_neg = sample_negative_edges(G_train, n=900, seed=int(STUDENTID))
    val_edges = VAL_PS + val_neg

    print("Adamic-Adar")
    AM = AdamicAdarModel(G_train)
    AA_ranking = AM.score_edges(val_edges)
    AA_accuracy = evaluate(AA_ranking, VAL_PS, top_k=TOP_K)
    print(f"Validation score: {AA_accuracy:.4f}")


    print("Graph convolution networks")
    feat_training = centralities(G_train)
    in_channels = feat_training.shape[1] 

    gcn_val = GCNModel(in_channels=in_channels, hidden_channels=128,
                       latent_dim=64, epochs=30000,lr=1e-3, dropout=0.1)
    print(f"Training for {2000} epochs on {gcn_val.device}...")
    gcn_val.fit(G_train, feat_training, debugmode=True)
    gcn_val.saving_weights(WEIGHTS_PATH)
    gcn_ranked = gcn_val.score_edges(val_edges)
    gcn_acc = evaluate(gcn_ranked, VAL_PS, top_k=TOP_K)
    print(f"Validation accuracy: {gcn_acc:.4f}")
    print(f"GCN={gcn_acc:.4f})")


    best = 'gcn' if gcn_acc >= AA_accuracy else 'adamic_adar'
    print(f"Best method: {best.upper()}")

    # Adamic seemed to be the best at 92% with my seed
    final_model = AdamicAdarModel(G)

    # score all 1000 test edges and keep the top 100
    top100 = final_model.score_edges(test_edges)[:TOP_K]
    save_pred(top100, OUTPUT_PATH)
    print(f"Top{TOP_K} predictions saved at {OUTPUT_PATH}")

    


if __name__ == "__main__":
    main()
