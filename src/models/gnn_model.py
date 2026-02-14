"""
Code authorship GNN: heterogeneous graph convolution + graph-level classification.

Owner: Person B (Models).
Input: torch_geometric.data.HeteroData from GraphProcessor.
Output: Logits of shape (batch_size, num_classes) for author classification (6 classes).
"""

from typing import Any

import torch
from torch import nn

# TODO: Add when implementing:
# from torch_geometric.nn import HeteroConv, ... (e.g. GCNConv, SAGEConv per edge type)
# from torch_geometric.nn import global_mean_pool  # or global_add_pool


class CodeAuthorshipGNN(nn.Module):
    """
    Heterogeneous GNN for code authorship attribution.

    Consumes HeteroData produced by GraphProcessor: multiple node types and edge types
    (e.g. AST, CFG, DDG). Uses HeteroConv (or equivalent) for message passing, then
    global pooling and a classifier head to predict author class (0..num_classes-1).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int = 6,
        num_layers: int = 2,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            in_channels: Node feature dimension (e.g. CodeBERT hidden size, 768).
            hidden_channels: Hidden dimension for GNN layers.
            num_classes: Number of author classes (default 6).
            num_layers: Number of graph convolution layers.
            **kwargs: Optional args (e.g. dropout, metadata for HeteroConv).
        """
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.num_layers = num_layers

        # TODO (Person B): Add HeteroConv layers.
        # - Build a HeteroConv wrapping one conv per (src_type, edge_type, dst_type),
        #   e.g. GCNConv or GraphSAGE, with in_channels -> hidden_channels for layer 0,
        #   then hidden_channels -> hidden_channels for subsequent layers.
        # - Store as self.convs = nn.ModuleList([hetero_conv_1, hetero_conv_2, ...]).
        self.convs = nn.ModuleList()  # placeholder

        # TODO: Add linear classifier: hidden_channels -> num_classes.
        self.classifier = nn.Linear(hidden_channels, num_classes)
        pass

    def forward(self, data: Any) -> torch.Tensor:
        """
        Forward pass: message passing over heterogeneous graph then graph-level prediction.

        Input:
            data: torch_geometric.data.HeteroData with:
                - data.node_stores: node types and .x (node features), .batch (optional).
                - data.edge_stores: edge_index per (src, rel, dst).
                - data.batch or data['batch']: graph batch index for pooling (if batched).

        Output:
            logits: Tensor of shape (batch_size, num_classes). If single graph,
                batch_size is 1.
        """
        # TODO (Person B): Implement forward.
        # 1. For each layer: x_dict = self.convs[i](x_dict, edge_index_dict).
        # 2. Optionally normalize/activate (e.g. ReLU, LayerNorm) after each conv.
        # 3. For graph-level readout: use global_mean_pool (or similar) with batch index
        #    to get one vector per graph: graph_emb = global_mean_pool(x, batch).
        # 4. logits = self.classifier(graph_emb).
        # 5. return logits
        pass
