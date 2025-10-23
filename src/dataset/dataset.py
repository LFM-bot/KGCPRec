import copy
import math
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset, DataLoader, default_collate
from src.utils.utils import neg_sample
from src.model.data_augmentation import Crop, Mask, Reorder, Insert, Substitute, KGInsert, KGSubstitute, \
    KGSubstitute_Sole, KGInsert_Sole, KGInsert_Sole_Uni, KGSubstitute_Sole_Uni
from src.model.data_augmentation import AUGMENTATIONS, OfflineItemSimilarity, OnlineItemSimilarity


def load_specified_dataset(model_name, config):
    if model_name in ['KGCPRec']:
        return KGCPRecDataset
    else:
        return SequentialDataset


class BaseSequentialDataset(Dataset):
    def __init__(self, config, data_pair, additional_data_dict=None, train=True):
        super(BaseSequentialDataset, self).__init__()
        self.batch_dict = {}
        self.num_users = config.num_users
        self.num_items = config.num_items
        self.config = config
        self.train = train
        self.dataset = config.dataset
        self.max_len = config.max_len
        self.item_seq = data_pair[0]
        self.label = data_pair[1]

    def get_SRtask_input(self, idx):
        item_seq = self.item_seq[idx]
        target = self.label[idx]

        seq_len = len(item_seq) if len(item_seq) < self.max_len else self.max_len
        item_seq = item_seq[-self.max_len:]
        item_seq = item_seq + (self.max_len - seq_len) * [0]

        assert len(item_seq) == self.max_len

        return (torch.tensor(item_seq, dtype=torch.long),
                torch.tensor(seq_len, dtype=torch.long),
                torch.tensor(target, dtype=torch.long))

    def __getitem__(self, idx):
        return self.get_SRtask_input(idx)

    def __len__(self):
        return len(self.item_seq)

    def collate_fn(self, x):
        return self.basic_SR_collate_fn(x)

    def basic_SR_collate_fn(self, x):
        """
        x: [(seq_1, len_1, tar_1), ..., (seq_n, len_n, tar_n)]
        """
        item_seq, seq_len, target = default_collate(x)
        self.batch_dict['item_seq'] = item_seq
        self.batch_dict['seq_len'] = seq_len
        self.batch_dict['target'] = target
        return self.batch_dict

    def update(self):
        pass


class SequentialDataset(BaseSequentialDataset):
    def __init__(self, config, data_pair, additional_data_dict=None, train=True):
        super(SequentialDataset, self).__init__(config, data_pair, additional_data_dict, train)


class KGCPRecDataset(BaseSequentialDataset):
    def __init__(self, config, data_pair, additional_data_dict=None, train=True):
        super(KGCPRecDataset, self).__init__(config, data_pair, additional_data_dict, train)
        self.mask_id = 0
        self.n_views = 2
        self.k_hop_neighbors_dict = additional_data_dict['k_hop_neighbors_dict']
        self.data_augmentation()
        self.seq_pos_set = self.prepare_seq_pos_set(self.k_hop_neighbors_dict)

    def data_augmentation(self):
        aug_seq = []
        aug_tar = []

        for seq in self.item_seq:
            if len(seq) <= self.max_len:
                continue
            trunc_seq = seq[:-self.max_len]
            trunc_tar = seq[-self.max_len]

            aug_seq.append(trunc_seq)
            aug_tar.append(trunc_tar)

        self.item_seq.extend(aug_seq)
        self.label.extend(aug_tar)

    def prepare_seq_pos_set(self, k_hop_neighbors_dict):
        all_seq_pos_item_set = []
        max_neighbor_size = len(k_hop_neighbors_dict[1])

        for seq, tar in zip(self.item_seq, self.label):
            seq_pos_item_seq = []

            target_seq = seq[1:] + [tar]
            if len(target_seq) < self.max_len:
                target_seq = [0] * (self.max_len - len(target_seq)) + target_seq
            else:
                target_seq = target_seq[-self.max_len:]

            for item in target_seq:
                if item != 0:
                    sub_set = k_hop_neighbors_dict[item]
                else:
                    sub_set = [0] * max_neighbor_size

                seq_pos_item_seq.append(sub_set)
            all_seq_pos_item_set.append(seq_pos_item_seq)

        return all_seq_pos_item_set

    def __getitem__(self, index):
        if not self.train:
            item_seq = self.item_seq[index]
            target = self.label[index]

            seq_len = len(item_seq) if len(item_seq) < self.max_len else self.max_len
            item_seq = item_seq[-self.max_len:]
            item_seq = (self.max_len - seq_len) * [0] + item_seq

            assert len(item_seq) == self.max_len

            return (torch.tensor(item_seq, dtype=torch.long),
                    torch.tensor(seq_len, dtype=torch.long),
                    torch.tensor(target, dtype=torch.long))

        # rec seq
        item_seq = self.item_seq[index]
        target = item_seq[1:] + [self.label[index]]
        item_seq = item_seq[-self.max_len:]
        target = target[-self.max_len:]

        seq_len = len(item_seq) if len(item_seq) < self.max_len else self.max_len
        tar_len = len(target) if len(target) < self.max_len else self.max_len

        item_seq = (self.max_len - seq_len) * [0] + item_seq
        target = (self.max_len - tar_len) * [0] + target

        assert len(item_seq) == self.max_len
        assert len(target) == self.max_len

        max_neighbor_size = len(self.k_hop_neighbors_dict[1])
        seq_neighbor_set = [[0] * max_neighbor_size if item == 0 else
                            self.k_hop_neighbors_dict[item] for item in item_seq]

        # positive set
        pos_set = self.seq_pos_set[index]

        cur_tensors = (torch.tensor(item_seq, dtype=torch.long),
                       torch.tensor(seq_len, dtype=torch.long),
                       torch.tensor(target, dtype=torch.long),
                       torch.tensor(seq_neighbor_set, dtype=torch.long),
                       torch.tensor(pos_set, dtype=torch.long))

        return cur_tensors

    def collate_fn(self, x):
        if not self.train:
            return self.basic_SR_collate_fn(x)

        item_seq, seq_len, target, seq_neighbor_set, pos_item_set = default_collate(x)

        self.batch_dict['item_seq'] = item_seq
        self.batch_dict['seq_len'] = seq_len
        self.batch_dict['target'] = target
        self.batch_dict['seq_neighbor_set'] = seq_neighbor_set
        self.batch_dict['pos_item_set'] = pos_item_set

        return self.batch_dict
