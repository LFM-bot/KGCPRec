import copy

import dgl
import scipy.sparse as sp
import numpy as np
# import torch_geometric.nn as gnn
# import torch_geometric.utils as g_utils
import torch.nn.functional as F
import torch.sparse
import torch
import torch.nn as nn
from scipy import sparse
from torch.nn import Parameter
# from torch_geometric.nn import MessagePassing
# from torch_geometric.nn.conv import GCNConv
from src.utils.utils import get_activate

class GGNN(nn.Module):
    """
    2016. GATED GRAPH SEQUENCE NEURAL NETWORKS. In Proceedings of ICLR.
    """

    def __init__(self, hidden_size, step=1):
        super(GGNN, self).__init__()
        self.step = step
        self.hidden_size = hidden_size
        self.input_size = hidden_size * 2
        self.gate_size = 3 * hidden_size
        self.w_ih = Parameter(torch.Tensor(self.gate_size, self.input_size))
        self.w_hh = Parameter(torch.Tensor(self.gate_size, self.hidden_size))
        self.b_ih = Parameter(torch.Tensor(self.gate_size))
        self.b_hh = Parameter(torch.Tensor(self.gate_size))
        self.b_iah = Parameter(torch.Tensor(self.hidden_size))
        self.b_oah = Parameter(torch.Tensor(self.hidden_size))

        self.linear_edge_in = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_edge_out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_edge_f = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def GNN_cell(self, A, pre_hidden):
        """
        A: adjacency matrices of session graph, including input and output matrices.
            [batch, max_node_num, max_node_num * 2]
        hidden: node initial embedding, [num_items, embed_size]
        """
        neighbor_info_in = torch.matmul(A[:, :, :A.shape[1]], self.linear_edge_in(pre_hidden)) + self.b_iah
        neighbor_info_out = torch.matmul(A[:, :, A.shape[1]:2 * A.shape[1]],
                                         self.linear_edge_out(pre_hidden)) + self.b_oah
        neighbor_info = torch.cat([neighbor_info_in, neighbor_info_out], 2)
        g_i = F.linear(neighbor_info, self.w_ih, self.b_ih)  # [batch, 3, dim]
        g_h = F.linear(pre_hidden, self.w_hh, self.b_hh)
        i_r, i_u, i_c = g_i.chunk(3, 2)  # [batch, dim]
        h_r, h_u, h_c = g_h.chunk(3, 2)
        reset_gate = torch.sigmoid(i_r + h_r)
        update_gate = torch.sigmoid(i_u + h_u)
        candidate = torch.tanh(i_c + reset_gate * h_c)
        new_hidden = (1 - update_gate) * pre_hidden + update_gate * candidate
        return new_hidden

    def forward(self, A, hidden):
        """
        A: adjacency matrices of session graph, including input and output matrices.
            [batch, max_node_num, max_node_num * 2]
        hidden: node initial embedding, [num_items, embed_size]
        """
        for i in range(self.step):
            hidden = self.GNN_cell(A, hidden)
        return hidden


def seq_to_graph(seq_list, node_size, k):
    """
    Args:
        seq_list: [B, L]
        node_size: node number
        k: window size
    Returns:
        csc_adj: [node_size, node_size]
    """

    row, col, data = [], [], []
    for item_list in seq_list:
        item_list_len = len(item_list)
        for item_idx in range(item_list_len - 1):
            target_num = min(k, item_list_len - item_idx - 1)
            if 0 == item_list[item_idx]:
                print(item_list)
            row += [item_list[item_idx]] * target_num
            col += item_list[item_idx + 1: item_idx + 1 + target_num]
            data.append(1 / np.arange(1, 1 + target_num))

    data = np.concatenate(data)
    row, col = np.array(row), np.array(col)
    row, col = row - 1, col - 1
    sparse_matrix = sp.csc_matrix((data, (row, col)), shape=(node_size, node_size))

    return sparse_matrix


def load_kg_graph(node_size, kg_relation_dict):
    sub_weight, comp_weight = 1., 1. / 2
    # sub_weight, comp_weight = 1., 1.
    data, row, col = [], [], []
    for row_item, rel_dict in kg_relation_dict.items():
        # s relation
        sub_item_list = rel_dict['s']
        if len(sub_item_list) > 0:
            row.extend([row_item] * len(sub_item_list))
            col.extend([row_item for row_item in sub_item_list])
            data.extend([sub_weight] * len(sub_item_list))

        # c relation
        comp_item_list = rel_dict['c']
        if len(comp_item_list) > 0:
            row.extend([row_item] * len(comp_item_list))
            col.extend([row_item for row_item in comp_item_list])
            data.extend([comp_weight] * len(comp_item_list))

    data = np.array(data)
    row, col = np.array(row), np.array(col)
    row, col = row - 1, col - 1
    csc_adj = sp.csc_matrix((data, (row, col)), shape=(node_size, node_size))

    return csc_adj


def graph_normalize(sparse_matrix, node_size):
    # normalization
    sparse_matrix = sparse_matrix + sparse_matrix.T + sp.eye(node_size)
    degree = np.array((sparse_matrix > 0).sum(1)).flatten()
    degree = np.nan_to_num(1 / degree, posinf=0)
    degree = sp.diags(degree)
    norm_adj = (degree @ sparse_matrix + sparse_matrix @ degree).tocoo()

    g = dgl.from_scipy(norm_adj)
    g.edata['weight'] = torch.tensor(norm_adj.data)

    adj_sparse = torch.sparse_coo_tensor(
        np.row_stack([norm_adj.row, norm_adj.col]),
        norm_adj.data,
        (node_size, node_size),
        dtype=torch.float32
    )

    return g, adj_sparse


def seq_to_graph_coo_matrix(seq_list, node_size, k):
    """
    Args:
        seq_list: [B, L]
        node_size: node number
        k: window size
    Returns:
        csc_adj: [node_size, node_size]
    """

    # construct in_batch graph
    data, row, col = [], [], []

    for i in range(len(seq_list)):
        cur_seq = seq_list[i]
        cur_len = len(cur_seq)
        for start_idx in range(cur_len - 1):
            if 0 == cur_seq[start_idx]:
                print(cur_seq)
            neighbor_num = min(k, cur_len - start_idx - 1)
            node1 = cur_seq[start_idx]
            row += [node1] * neighbor_num
            node2_list = cur_seq[start_idx + 1: start_idx + 1 + neighbor_num]
            col += node2_list

            data.append(1. / np.arange(1, 1 + neighbor_num))

    data = np.concatenate(data)
    row, col = np.array(row), np.array(col)
    csc_adj = sp.csc_matrix((data, (row, col)), shape=(node_size, node_size))

    # symmetrize and add self-loop
    sparse_matrix = csc_adj + csc_adj.T + sp.eye(node_size)
    # normalization
    degree = np.array((sparse_matrix > 0).sum(1)).flatten()
    degree = np.nan_to_num(1 / degree, posinf=0)
    degree = sp.diags(degree)
    norm_adj = (degree @ sparse_matrix + sparse_matrix @ degree).tocoo()

    return norm_adj
