import argparse
from src.train.trainer import load_trainer

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Model
    parser.add_argument('--model', default='KGCPRec', type=str)
    parser.add_argument('--model_type', default='Knowledge', choices=['Sequential', 'Knowledge'])
    parser.add_argument('--kg_data_type', default='pretrain', type=str, choices=['pretrain', 'jointly_train', 'other'])
    # seq cl
    parser.add_argument('--insert_ratio', default=0.4, type=float, help='KG-insert ratio')
    parser.add_argument('--substitute_ratio', default=0.6, type=float, help='KG-substitute ratio')
    parser.add_argument('--scl_readout', default='cat', choices=['cat', 'indexing', 'mean', 'sum'],
                        help='aggregation function for representations in different steps')
    parser.add_argument('--use_linear', action='store_false', help='use linear for seq cl')
    parser.add_argument('--lamda_seq', default=0.1, type=float, help='weight for seq CL loss')
    parser.add_argument('--seq_temp', default=1., type=float, help='temperature for seq cl')
    parser.add_argument('--k_hop', default=1, type=int, help='use k-hop neighbors')
    parser.add_argument('--p', default=0.6, type=float, help='removed edge ratio')  # 0.6
    parser.add_argument('--kg_p', default=0.3, type=float, help='added edge ratio')  # 0.3
    parser.add_argument('--node_mask_ratio', default=0.6, type=float, help='masked node ratio')  # 0.6
    # graph cl
    parser.add_argument('--beta', default=0.6, type=float, help='knowledge-guided graph perturbation ratio')
    parser.add_argument('--graph_noise', default=0.1, type=float, help='graph noise ratio')
    parser.add_argument('--gnn_layers', default=2, type=int, help='gnn layer number')
    parser.add_argument('--window_size', default=2, type=int, help='slide window size for graph construction')
    parser.add_argument('--gcl_readout', default='mean', type=str, choices=['mean', 'cat', 'sum', 'last'],
                        help='aggregation function for representations in different gnn layers')
    parser.add_argument('--normalize', action='store_false', help='use normalization for graph cl')
    parser.add_argument('--lamda_graph', default=0.1, type=float, help='weight for graph cl loss')
    parser.add_argument('--graph_temp', default=0.2, type=float, help='temperature for graph cl')
    # Transformer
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
    # Data
    parser.add_argument('--dataset', default='last-fm', type=str)
    parser.add_argument('--item_id_pad', default=0, type=int, help='id = original_id + item_id_pad')
    parser.add_argument('--data_aug', action='store_true', help='data augmentation')
    parser.add_argument('--separator', default=' ', type=str, help='separator to split item sequence')
    parser.add_argument('--noise_ratio', default=0.5, type=float)
    # Training
    parser.add_argument('--epoch_num', default=500, type=int)
    parser.add_argument('--seed', default=2024, type=int)
    parser.add_argument('--train_batch', default=256, type=int)  # 256
    parser.add_argument('--learning_rate', default=1e-3, type=float)
    parser.add_argument('--l2', default=0., type=float, help='l2 normalization')  # 1e-6
    parser.add_argument('--patience', default=40, help='early stop patience')
    parser.add_argument('--device', default='cuda:0', type=str )
    parser.add_argument('--mark', default='kg-test', type=str)
    # Evaluation
    parser.add_argument('--eval_batch', default=512, type=int)
    parser.add_argument('--split_type', default='valid_and_test', choices=['valid_only', 'valid_and_test'])
    parser.add_argument('--split_mode', default='LS', type=str, help='[LS, LS_R@0.x, PS]')
    parser.add_argument('--eval_mode', default='full', help='[uni100, pop100, full]')
    parser.add_argument('--k', default=[5, 10, 20, 50], help='rank k for each metric')
    parser.add_argument('--metric', default=['hit', 'ndcg'], help='[hit, ndcg, mrr, recall]')
    parser.add_argument('--valid_metric', default='ndcg@20', help='indicator to apply early stop')
    parser.add_argument('--mask_history', action='store_true', help='mask scores for historical items')

    config = parser.parse_args()

    trainer = load_trainer(config)
    trainer.start_training()


