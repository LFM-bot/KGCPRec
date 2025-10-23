import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import sampler
from src.model.abstract_recommeder import AbstractRecommender
from src.model.data_augmentation import CropAugmentor, MaskAugmentor, ReorderAugmentor, LearnableInsertAugmentor, \
    LearnableSubstituteAugmentor
from src.model.loss import InfoNCELoss
from src.model.recbole_trm_encoder import Encoder, LayerNorm
import numpy as np
import scipy.sparse as sp
import dgl
from dgl.nn.pytorch.conv import GraphConv
from src.utils.utils import HyperParamDict


class KGCPRec(AbstractRecommender):
    def __init__(self, config, additional_data_dict):
        super(KGCPRec, self).__init__(config)
        self.num_users = config.num_users

        self.attn_bias = config.attn_bias
        self.use_pos_emb = config.use_pos_emb
        self.embed_size = config.embed_size
        self.p = config.p
        self.kg_p = config.kg_p
        self.node_mask_ratio = config.node_mask_ratio
        self.initializer_range = config.initializer_range

        # seq cl
        self.scl_readout_type = config.scl_readout
        self.use_linear = config.use_linear
        self.lamda_seq = config.lamda_seq
        self.seq_temp = config.seq_temp
        self.aug_types = ['insert', 'substitute']

        # graph cl
        self.beta = config.beta
        self.graph_noise = config.graph_noise
        self.gnn_layers = config.gnn_layers
        self.gcl_readout_type = config.gcl_readout
        self.normalize = config.normalize
        self.lamda_graph = config.lamda_graph
        self.graph_temp = config.graph_temp

        self.node_set = additional_data_dict['node_set']
        self.norm_adj = additional_data_dict['norm_adj']
        self.kg_norm_adj = additional_data_dict['kg_adj_sparse']
        self.drop_prob = self.edge_sampling_probs(self.norm_adj, self.norm_adj)
        self.add_prob = self.edge_sampling_probs(self.kg_norm_adj, self.norm_adj, inverse=True)

        self.g = additional_data_dict['g'].to(self.dev)
        self.adj_dense = self.norm_adj.to_dense()

        kg_embeddings = additional_data_dict['kg_map']
        self.item_embeddings = nn.Embedding(self.num_items, self.embed_size, padding_idx=0)

        # seq encoding module
        self.position_embeddings = nn.Embedding(config.max_len, self.embed_size)
        self.item_encoder = Encoder(hidden_size=self.embed_size,
                                    num_hidden_layers=config.num_blocks,
                                    num_attention_heads=config.num_heads,
                                    hidden_dropout_prob=config.hidden_dropout,
                                    attention_probs_dropout_prob=config.attn_dropout,
                                    hidden_act=config.hidden_act)
        self.linear = nn.Linear(self.embed_size, self.embed_size)

        self.mlp = nn.Sequential(nn.Linear(self.embed_size * 2, self.embed_size),
                                 nn.Sigmoid(),
                                 nn.Linear(self.embed_size, 1))

        self.augmentors = {'insert': LearnableInsertAugmentor(config.insert_ratio, self.mlp, self.item_embeddings),
                           'substitute': LearnableSubstituteAugmentor(config.substitute_ratio, self.mlp,
                                                                      self.item_embeddings)}

        self.LayerNorm = LayerNorm(self.embed_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout)

        # graph encoding module
        self.gnn_encoder = GraphConv(1, 1, weight=False, bias=False, norm='none')

        # loss function
        self.nce_loss = InfoNCELoss()
        self.criterion = nn.CrossEntropyLoss()

        self.apply(self.init_weights)

        kg_embeddings = kg_embeddings[:self.num_items]
        self.item_embeddings.weight.data.copy_(kg_embeddings)

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def calc_loss(self, data_dict):
        item_seq, seq_len, target = self.load_basic_SR_data(data_dict)
        seq_neighbor_set = data_dict['seq_neighbor_set']  # [B, L, N_size]
        pos_set = data_dict['pos_item_set']

        seq_embeddings = self.seq_encoding(item_seq)  # [B, L, D]

        # seq-level cl
        aug_type1, aug_type2 = np.random.choice(self.aug_types, 2, replace=True)
        augmentor1, augmentor2 = self.augmentors[aug_type1], self.augmentors[aug_type2]

        out1 = augmentor1.transform(item_seq, seq_len, seq_embeddings=seq_embeddings, seq_neighbor_set=seq_neighbor_set)
        out2 = augmentor2.transform(item_seq, seq_len, seq_embeddings=seq_embeddings, seq_neighbor_set=seq_neighbor_set)
        aug_seq_1, aug_len_1, aug_emb_1 = out1['aug_seq'], out1['aug_seq_len'], out1['aug_seq_emb']
        aug_seq_2, aug_len_2, aug_emb_2 = out2['aug_seq'], out2['aug_seq_len'], out2['aug_seq_emb']

        aug_seq_emb_1 = self.scl_readout(self.seq_encoding(aug_seq_1, input_embedding=aug_emb_1), aug_len_1)
        aug_seq_emb_2 = self.scl_readout(self.seq_encoding(aug_seq_2, input_embedding=aug_emb_2), aug_len_2)

        scl_loss = self.nce_loss(aug_seq_emb_1, aug_seq_emb_2, temp=self.seq_temp)

        # rec loss
        valid_mask = (item_seq > 0).view(-1).bool()  # [B, L]
        seq_embeddings = seq_embeddings.view(-1, self.embed_size)[valid_mask]  # [B, D]
        target = target.view(-1)[valid_mask]
        pos_set = pos_set.view(-1, pos_set.size(-1))[valid_mask]  # [B, M]

        candidates = self.item_embeddings.weight
        raw_logits = seq_embeddings @ candidates.transpose(0, 1)  # [B, num_items]

        M = pos_set.size(-1)
        cand_neighbor_emb = self.item_embeddings(pos_set)  # [B, M, D]
        mlp_input = torch.cat([cand_neighbor_emb,  # [B, M, 2D]
                               seq_embeddings.unsqueeze(1).repeat(1, M, 1)], -1)
        weights = F.sigmoid(self.mlp(mlp_input).squeeze()).detach()  # [B, M]
        # weights = F.sigmoid(self.mlp(mlp_input).squeeze())  # [B, M]
        rec_loss = self.kg_guided_rec_cl(raw_logits, pos_set, pos_set, target, weights)

        # graph-level cl
        node_embeddings = self.item_embeddings.weight[1:]
        aug_g1_emb = self.gcl_readout(self.g_encoding(node_embeddings, noise=True, mask=True, add_kg=True))
        aug_g2_emb = self.gcl_readout(self.g_encoding(node_embeddings, noise=True, mask=True, add_kg=False))

        gcl_target_node = torch.unique(target) - 1  # remove 0
        tar_g1_emb = aug_g1_emb[gcl_target_node]
        tar_g2_emb = aug_g2_emb[gcl_target_node]

        if self.normalize:
            tar_g1_emb = F.normalize(tar_g1_emb)
            tar_g2_emb = F.normalize(tar_g2_emb)

        gcl_loss = self.nce_loss(tar_g1_emb, tar_g2_emb, temp=self.graph_temp)

        return rec_loss + self.lamda_seq * scl_loss + self.lamda_graph * gcl_loss

    def forward(self, data_dict):
        item_seq = data_dict['item_seq']

        sequence_output = self.seq_encoding(item_seq)
        seq_embedding = sequence_output[:, -1, :]
        logits = seq_embedding @ self.item_embeddings.weight.transpose(0, 1)

        return logits

    def get_attention_mask(self, item_seq):
        attention_mask = (item_seq > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).to(self.dev)  # torch.uint8
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        return extended_attention_mask

    def add_position_embedding(self, sequence, input_embedding=None):
        seq_length = sequence.size(1)

        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)

        item_embeddings = self.item_embeddings(sequence) if input_embedding is None else input_embedding
        position_embeddings = self.position_embeddings(position_ids)

        if self.use_pos_emb:
            sequence_emb = item_embeddings + position_embeddings
        else:
            sequence_emb = item_embeddings

        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb

    def seq_encoding(self, item_seq, attn_bias=None, input_embedding=None):
        attention_mask = self.get_attention_mask(item_seq)
        sequence_emb = self.add_position_embedding(item_seq, input_embedding)

        item_encoded_layers = self.item_encoder(sequence_emb, attention_mask,
                                                output_all_encoded_layers=True,
                                                att_bias=attn_bias)
        sequence_output = item_encoded_layers[-1]

        return sequence_output

    def scl_readout(self, seq_embeddings, seq_len):
        """
        Readout function for sequence-level contrastive learning.

        Args:
            seq_embeddings: [B, L, D]
            seq_len: [B]

        Returns:
            scl_embeddings: [B, *]
        """
        if self.use_linear:
            seq_embeddings = self.linear(seq_embeddings)

        if self.scl_readout_type == 'cat':
            scl_embeddings = seq_embeddings.view(seq_embeddings.size(0), -1)
        elif self.scl_readout_type == 'indexing':
            scl_embeddings = self.gather_index(seq_embeddings, seq_len - 1)
        elif self.scl_readout_type == 'mean':
            scl_embeddings = seq_embeddings.mean(1)
        elif self.scl_readout_type == 'sum':
            scl_embeddings = seq_embeddings.sum(1)
        else:
            raise KeyError(f'Invalid scl_readout: {self.scl_readout_type}. Choose from [cat, indexing, mean, sum] !')

        return scl_embeddings

    def kg_guided_rec_cl(self, raw_logits, pos_set1, pos_set2, target, weight):
        # pos & neg mask
        pos_mask = torch.zeros_like(raw_logits).bool().to(self.dev)
        sub_pos_mask = pos_mask.scatter(-1, pos_set1, 1)
        all_pos_mask = sub_pos_mask.scatter(-1, pos_set2, 1)
        all_pos_mask[:, 0], sub_pos_mask[:, 0] = 0, 0

        # pos & neg logits
        neg_logits = torch.masked_fill(raw_logits, all_pos_mask, float('-inf'))
        neg_logits = neg_logits.exp().sum(-1, keepdim=True)  # [B, 1]
        pos_logits = raw_logits.exp()

        # rec loss
        pos_log_logits = torch.log(pos_logits / neg_logits)  # [B, N]
        tar_log_logits = pos_log_logits.gather(-1, target.unsqueeze(-1)).squeeze()
        pos_log_logits = torch.masked_fill(pos_log_logits, ~sub_pos_mask, 0)
        pos_size = sub_pos_mask.sum(-1)
        pos_size = torch.where(pos_size == 0, 1, pos_size)

        weight_ = torch.zeros_like(pos_log_logits, device=self.dev)
        weight = weight_.scatter(-1, pos_set1, weight)
        pos_log_logits = (weight * pos_log_logits).sum(-1) / pos_size + tar_log_logits
        rec_loss = - pos_log_logits.mean()

        return rec_loss

    def g_encoding(self, node_emb, batch_preference=None, noise=False, mask=False, add_kg=False):
        """
        Multi-layer GCN encoding.

        Args:
            node_emb: [node_size, D]
            batch_preference: [1, embed_size]
            noise (bool): if add noise

        Returns:
            embeddings_list (List[Tensor]): gnn_layers x [node_size, D]
        """
        embeddings_list = [node_emb]
        if mask:
            node_emb = self.random_feature_masking(node_emb, p=self.node_mask_ratio)

        for layer_idx in range(self.gnn_layers):
            if noise:

                removed_adj = -self.edge_sampling(self.norm_adj, p=self.p, prob=self.drop_prob)
                noise_edge = removed_adj
                if add_kg:
                    noise_edge = self.edge_sampling(self.kg_norm_adj, p=self.kg_p, prob=self.add_prob)

                # noise_emb = self.graph_noise * noise_adj @ node_emb
                noise_emb = noise_edge @ node_emb
                node_emb = self.gnn_encoder(self.g, node_emb) + noise_emb
            else:
                node_emb = self.gnn_encoder(self.g, node_emb)
            embeddings_list.append(node_emb)

        return embeddings_list

    def gcl_readout(self, gnn_embedding_list):
        """
        Readout function for graph-level contrastive learning.

        Args:
            gnn_embedding_list (List[Tensor]): gnn_layers x [node_size, D]

        Returns:
            gcl_embeddings: [node_size, D]
        """
        gnn_embeddings = torch.stack(gnn_embedding_list, 1)  # [node_sze, gnn_layers, D]
        node_size = gnn_embeddings.size(0)

        if self.gcl_readout_type == 'mean':
            gcl_embeddings = gnn_embeddings.mean(1)
        elif self.gcl_readout_type == 'cat':
            gcl_embeddings = gnn_embeddings.view(node_size, -1)
        elif self.gcl_readout_type == 'sum':
            gcl_embeddings = gnn_embeddings.sum(1)
        elif self.gcl_readout_type == 'last':
            gcl_embeddings = gnn_embeddings[:, -1, :]
        else:
            raise KeyError(f'Invalid gcl_readout: {self.gcl_readout_type}. Choose from [mean, , mean, sum] !')

        return gcl_embeddings

    def random_feature_masking(self, node_emb: torch.Tensor, p: float) -> torch.Tensor:

        assert 0 <= p <= 1, " p must between [0, 1]"

        if p == 0:
            return node_emb.clone()

        mask = torch.rand_like(node_emb) > p
        masked_emb = node_emb * mask.float()
        return masked_emb

    def edge_sampling(self, norm_adj: torch.Tensor, p: float, prob=None) -> torch.Tensor:

        assert norm_adj.is_sparse, "norm_adj must be sparse tensor"
        assert 0 <= p <= 1, " p must between [0, 1]"

        indices = norm_adj._indices()  # shape [2, nnz]
        values = norm_adj._values()  # shape [nnz]
        nnz = values.shape[0]

        del_num = int(p * nnz)
        if del_num == 0:
            return torch.sparse_coo_tensor(norm_adj.shape, dtype=norm_adj.dtype, device=norm_adj.device)

        if prob == None:
            perm = torch.randperm(nnz)[:del_num]
        else:
            perm = torch.multinomial(prob, del_num, replacement=False).to(norm_adj.device)

        selected_indices = indices[:, perm]
        selected_values = values[perm]

        noise_adj = torch.sparse_coo_tensor(selected_indices, selected_values, norm_adj.shape,
                                            dtype=norm_adj.dtype, device=norm_adj.device)
        return noise_adj

    def edge_sampling_probs(
            self,
            target_adj: torch.Tensor,
            pivot_adj: torch.Tensor,
            inverse: bool = False
    ) -> torch.Tensor:

        assert target_adj.is_sparse and pivot_adj.is_sparse
        assert target_adj.shape == pivot_adj.shape

        N = pivot_adj.shape[0]

        degrees = torch.sparse.sum(pivot_adj, dim=1).to_dense()  # shape: [N]

        indices = target_adj._indices()  # shape: [2, num_kg_edges]
        row, col = indices[0], indices[1]

        deg_agg = torch.minimum(degrees[row], degrees[col])

        if inverse:
            deg_agg = torch.clamp(deg_agg, min=1e-8)
            weights = 1.0 / deg_agg
        else:
            weights = deg_agg

        probs = weights / weights.sum()
        return probs


def KGCPRec_config():
    parser = HyperParamDict('KGCPRec default hyper-parameters')
    parser.add_argument('--model', default='KGCPRec', type=str)
    parser.add_argument('--model_type', default='Sequential', choices=['Sequential', 'Knowledge'])
    # seq cl
    parser.add_argument('--insert_ratio', default=0.2, type=float, help='KG-insert ratio')
    parser.add_argument('--substitute_ratio', default=0.7, type=float, help='KG-substitute ratio')
    parser.add_argument('--scl_readout', default='cat', choices=['cat', 'indexing', 'mean', 'sum'],
                        help='aggregation function for representations in different steps')
    parser.add_argument('--use_linear', action='store_true', help='use linear for seq cl')
    parser.add_argument('--lamda_seq', default=0.1, type=float, help='weight for seq CL loss')
    parser.add_argument('--seq_temp', default=1., type=float, help='temperature for seq cl')
    parser.add_argument('--k_hop', default=1, type=int, help='use k-hop neighbors')
    # graph cl
    parser.add_argument('--beta', default=0.5, type=float, help='knowledge-guided graph perturbation ratio')
    parser.add_argument('--graph_noise', default=0.1, type=float, help='graph noise ratio')
    parser.add_argument('--gnn_layers', default=2, type=int, help='gnn layer number')
    parser.add_argument('--window_size', default=2, type=int, help='slide window size for graph construction')
    parser.add_argument('--gcl_readout', default='mean', type=str, choices=['mean', 'cat', 'sum', 'last'],
                        help='aggregation function for representations in different gnn layers')
    parser.add_argument('--normalize', action='store_false', help='use normalization for graph cl')
    parser.add_argument('--lamda_graph', default=0.1, type=float, help='weight for graph cl loss')
    parser.add_argument('--graph_temp', default=0.2, type=float, help='temperature for graph cl')
    # Transformer
    parser.add_argument('--p', default=0.5, type=float, help='weight for pos item in rec loss')
    parser.add_argument('--attn_bias', default=1.0, type=float, help='whether use attention bias')
    parser.add_argument('--use_pos_emb', action='store_false', help='whether use position embedding')
    parser.add_argument('--hidden_act', default='gelu', type=str, help='trm activation function')
    parser.add_argument('--embed_size', default=64, type=int, help='embedding dimension')
    parser.add_argument('--ffn_hidden', default=256, type=int, help='hidden dim for feed forward network')
    parser.add_argument('--num_blocks', default=2, type=int, help='number of transformer block')
    parser.add_argument('--num_heads', default=2, type=int, help='number of head for multi-head attention')
    parser.add_argument('--hidden_dropout', default=0.5, type=float, help='hidden state dropout rate')
    parser.add_argument('--attn_dropout', default=0.5, type=float, help='dropout rate for attention')
    parser.add_argument('--layer_norm_eps', default=1e-12, type=float, help='transformer layer norm eps')
    parser.add_argument('--initializer_range', default=0.02, type=float, help='transformer params initialize range')
    # rec loss
    parser.add_argument('--loss_type', default='CUSTOM', type=str, choices=['CE', 'BPR', 'BCE', 'CUSTOM'])

    return parser
