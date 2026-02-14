"""
Graph processor: converts Joern CPG JSON into PyTorch Geometric HeteroData.

Owner: Person A (Data / Features).
Input: Joern JSON file path (see data/graphs/train/*.json).
Output: torch_geometric.data.HeteroData ready for GNN forward pass.
"""

from pathlib import Path
from typing import Any

# TODO: Add when implementing:
# import torch
# from torch_geometric.data import HeteroData


class GraphProcessor:
    """
    Converts Joern code property graph (CPG) JSON files into PyG HeteroData.

    Each Joern JSON contains a "graphs" array; each graph has "name" and "dot"
    (DOT format with nodes and edges). This class parses that structure and
    produces a single HeteroData instance per file (or per graph, depending on
    design choice—see TODO below).
    """

    def __init__(self, max_seq_length: int = 512) -> None:
        """
        Args:
            max_seq_length: Maximum token sequence length for CodeBERT (for padding/truncation).
        """
        self.max_seq_length = max_seq_length
        # TODO: Optionally load CodeBERT tokenizer here for reuse:
        # from transformers import AutoTokenizer
        # self.tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        pass

    def process_json_to_pyg(self, json_path: str | Path) -> "HeteroData":
        """
        Load a Joern JSON, extract nodes/edges, tokenize with CodeBERT, and build HeteroData.

        Input:
            json_path: Path to a Joern JSON file (e.g. data/graphs/train/0.json).
                Expected structure: {"graphs": [{"name": "...", "dot": "digraph ... { ... }"}, ...]}.

        Output:
            A torch_geometric.data.HeteroData object with at least:
            - Node type(s) and node feature tensors (e.g. x with shape [num_nodes, hidden_dim]
              from CodeBERT embeddings, or raw token ids if the model embeds internally).
            - Edge index (and optionally edge type) for each relation (e.g. AST, CFG, DDG).
            - Optional: batch/graph-level label and batch index for multi-graph batching.

        TODO (Person A):
            1. Parse the JSON and extract the "graphs" array.
            2. For each graph (or merge into one—decide whether one JSON = one HeteroData
               or one DOT subgraph = one HeteroData), parse the DOT string to get:
               - Node IDs and labels (e.g. METHOD, BLOCK, IDENTIFIER, LITERAL; and code text).
            3. Build node type mapping (e.g. "ast", "cfg" node types) and edge lists from
               DOT edges (labels like "AST:", "CFG:", "DDG:").
            4. Tokenize node text/code with CodeBERT (microsoft/codebert-base) to get
               embeddings or input_ids; store as node features.
            5. Construct HeteroData: add node stores, edge indices, and node feature tensors.
            6. Return the HeteroData instance.
        """
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"Joern JSON not found: {json_path}")

        # TODO: Implement full pipeline:
        # data = self._load_json(json_path)
        # nodes, edges = self._parse_dot(data)
        # node_features = self._tokenize_with_codebert(nodes)
        # hetero_data = self._build_hetero_data(nodes, edges, node_features)
        # return hetero_data
        pass
