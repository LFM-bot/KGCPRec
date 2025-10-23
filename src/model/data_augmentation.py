import copy
import math
import random
import numpy as np
import torch
import math
import torch.nn.functional as F


class AbstractDataAugmentor:
    def __init__(self, aug_ratio):
        self.aug_ratio = aug_ratio

    def transform(self, item_seq, seq_len):
        """
        :param item_seq: torch.LongTensor, [batch, max_len]
        :param seq_len: torch.LongTensor, [batch]
        :return: aug_seq: torch.LongTensor, [batch, max_len]
        """
        raise NotImplementedError


class LearnableInsertAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio, mlp, item_embeddings):
        super(LearnableInsertAugmentor, self).__init__(aug_ratio)
        self.mlp = mlp
        self.item_embeddings = item_embeddings

    def transform(self, item_seq, seq_len, **args):
        B, L = item_seq.size()
        l = int(L * self.aug_ratio)  # aug size
        dev = item_seq.device
        neighbor_set = args['seq_neighbor_set']  # [B, L, M]
        seq_embeddings = args['seq_embeddings']  # [B, L, D]
        M = neighbor_set.size(-1)  # neighbor size

        indices = torch.multinomial(torch.ones(L, ).to(dev), l)  # [l]
        indices, _ = torch.sort(indices)

        seq_neighbor_emb = self.item_embeddings(neighbor_set)  # [B, L, M, D]
        mlp_input = torch.cat([seq_neighbor_emb,  # [B, L, M, 2D]
                               seq_embeddings.unsqueeze(2).repeat(1, 1, M, 1)], -1)

        mlp_input = mlp_input[:, indices, :, :]
        logits = self.mlp(mlp_input).squeeze()  # [B, l, M]
        prob = F.gumbel_softmax(logits, tau=1, hard=False).unsqueeze(2)  # [B, l, 1, M]
        candidate_neighbor_emb = seq_neighbor_emb[:, indices, :, :]  # [B, l, M, D]
        aug_item_emb = prob @ candidate_neighbor_emb  # [B, l, 1, D]
        aug_item_emb = aug_item_emb.squeeze()  # [B, l, D]

        aug_seq_emb = self.insert_embedding(item_seq, aug_item_emb, indices)
        aug_seq, aug_seq_len = self.insert_item_token(item_seq, indices)

        return {'aug_seq': aug_seq, 'aug_seq_len': aug_seq_len, 'aug_seq_emb': aug_seq_emb}

    def insert_embedding(self, item_seq, aug_item_emb, indices):
        """
        item_seq: [B, L]
        aug_item_emb: [B, M, D]
        indices: [M]
        """
        L = item_seq.size(-1)
        item_seq_emb = self.item_embeddings(item_seq)

        B_, L, D = item_seq_emb.shape
        M = aug_item_emb.shape[1]
        device = item_seq_emb.device

        new_L = L + M
        C = torch.zeros(B_, new_L, D, device=device, dtype=item_seq_emb.dtype)

        insert_mask = torch.zeros(new_L, dtype=torch.bool, device=device)
        insert_mask[indices] = True

        keep_indices = (~insert_mask).nonzero(as_tuple=False).squeeze()

        C[:, keep_indices] = item_seq_emb

        C[:, indices] = aug_item_emb

        return C[:, -L:, :]

    def insert_item_token(self, item_seq, indices):
        """
        item_seq: [B, L]
        aug_item_emb: [B, M, D]
        indices: [M]
        """
        l = indices.size(-1)
        B, L = item_seq.shape
        device = item_seq.device

        new_L = L + l
        new_item_seq = torch.zeros(B, new_L, device=device, dtype=item_seq.dtype)

        insert_mask = torch.zeros(new_L, dtype=torch.bool, device=device)
        insert_mask[indices] = True

        keep_indices = (~insert_mask).nonzero(as_tuple=False).squeeze()

        new_item_seq[:, keep_indices] = item_seq

        new_item_seq[:, indices] = 1

        aug_seq = new_item_seq[:, -L:]
        aug_seq_len = (aug_seq > 0).sum(-1)

        return aug_seq, aug_seq_len


class LearnableSubstituteAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio, mlp, item_embeddings):
        super(LearnableSubstituteAugmentor, self).__init__(aug_ratio)
        self.mlp = mlp
        self.item_embeddings = item_embeddings

    def transform(self, item_seq, seq_len, **args):
        B, L = item_seq.size()
        l = int(L * self.aug_ratio)  # aug size
        dev = item_seq.device
        neighbor_set = args['seq_neighbor_set']  # [B, L, M]
        seq_embeddings = args['seq_embeddings']  # [B, L, D]
        M = neighbor_set.size(-1)  # neighbor size

        indices = torch.multinomial(torch.ones(L, ).to(dev), l)  # [l]
        indices, _ = torch.sort(indices)

        seq_neighbor_emb = self.item_embeddings(neighbor_set)  # [B, L, M, D]
        mlp_input = torch.cat([seq_neighbor_emb,  # [B, L, M, 2D]
                               seq_embeddings.unsqueeze(2).repeat(1, 1, M, 1)], -1)

        mlp_input = mlp_input[:, indices, :, :]
        logits = self.mlp(mlp_input).squeeze()  # [B, l, M]
        prob = F.gumbel_softmax(logits, tau=1, hard=False).unsqueeze(2)  # [B, l, 1, M]
        candidate_neighbor_emb = seq_neighbor_emb[:, indices, :, :]  # [B, l, M, D]
        aug_item_emb = prob @ candidate_neighbor_emb  # [B, l, 1, D]
        aug_item_emb = aug_item_emb.squeeze()  # [B, l, D]

        aug_seq_emb = self.substitute_embedding(item_seq, aug_item_emb, indices)

        return {'aug_seq': item_seq, 'aug_seq_len': seq_len, 'aug_seq_emb': aug_seq_emb}

    def substitute_embedding(self, item_seq, aug_item_emb, indices):
        """
        item_seq: [B, L]
        aug_item_emb: [B, M, D]
        indices: [M]
        """
        item_emb = self.item_embeddings(item_seq)
        item_emb[:, indices, :] = aug_item_emb
        return item_emb


class CropAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio):
        super(CropAugmentor, self).__init__(aug_ratio)

    def transform(self, item_seq, seq_len, **args):
        """
        :param item_seq: torch.LongTensor, [batch, max_len]
        :param seq_len: torch.LongTensor, [batch]
        :return: aug_seq: torch.LongTensor, [batch, max_len]
        """
        dev = item_seq.device
        B, L = item_seq.shape
        num_crop = int(L * self.aug_ratio)

        start = torch.randint(0, L - num_crop + 1, (1,), device=dev).item()
        end = start + num_crop

        # 克隆原序列
        cropped_seq = item_seq[:, start:end]
        padding_seq = torch.zeros(B, L - num_crop, device=dev, dtype=item_seq.dtype)
        aug_seq = torch.cat([padding_seq, cropped_seq], -1)
        aug_seq_len = (aug_seq > 0).long().sum(-1)

        return {'aug_seq': aug_seq, 'aug_seq_len': aug_seq_len, 'aug_seq_emb': None}


class MaskAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio, mask_id=0):
        super(MaskAugmentor, self).__init__(aug_ratio)
        self.mask_id = mask_id

    def transform(self, item_seq, seq_len, **args):
        """
        :param item_seq: torch.LongTensor, [batch, max_len]
        :param seq_len: torch.LongTensor, [batch]
        :return: aug_seq: torch.LongTensor, [batch, max_len]
        """
        max_len = item_seq.size(-1)
        aug_seq = item_seq.clone()
        aug_seq_len = seq_len.clone()
        # get mask item id
        mask_item_size = math.ceil(max_len * self.aug_ratio)
        prob = torch.ones_like(item_seq, device=seq_len.device).float()
        masked_item_id = torch.multinomial(prob, mask_item_size)
        # mask
        aug_seq = aug_seq.scatter(-1, masked_item_id, self.mask_id)

        return {'aug_seq': aug_seq, 'aug_seq_len': aug_seq_len, 'aug_seq_emb': None}


class ReorderAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio):
        super(ReorderAugmentor, self).__init__(aug_ratio)

    def transform(self, item_seq, seq_len, **args):
        """
        Parameters
        ----------
        item_seq: [batch_size, max_len]
        seq_len: [batch_size]

        Returns
        -------
        aug_item_seq: [batch_size, max_len]
        aug_seq_len: [batch_size]
        """
        dev = item_seq.device
        B, L = item_seq.shape
        num_shuffle = int(L * self.aug_ratio)

        start = torch.randint(0, L - num_shuffle + 1, (1,), device=dev).item()
        end = start + num_shuffle
        indices = torch.arange(start, end, device=dev)

        # 克隆原序列
        aug_item_seq_ = item_seq.clone()

        # 对这个连续区间进行打乱（对每个 batch 一样的打乱顺序）
        shuffled_indices = indices[torch.randperm(num_shuffle, device=dev)]
        aug_item_seq_[:, indices] = item_seq[:, shuffled_indices]

        # 统计每行 0 的数量
        is_zero_mask = (aug_item_seq_ == 0)
        zero_size = is_zero_mask.sum(dim=1)
        non_zero_mask = ~is_zero_mask

        # 构造 mask 来放置 0
        pos = torch.arange(L, device=dev).unsqueeze(0).expand(B, -1)  # [B, num_shuffle]
        zero_pos_mask = pos < zero_size.unsqueeze(1)  # 0 位置 mask
        non_zero_pos_mask = ~zero_pos_mask

        aug_item_seq = torch.zeros_like(aug_item_seq_).to(device=dev)
        aug_item_seq[non_zero_pos_mask] = aug_item_seq_[non_zero_mask]

        return {'aug_seq': aug_item_seq, 'aug_seq_len': seq_len, 'aug_seq_emb': None}


class RepeatAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio):
        super(RepeatAugmentor, self).__init__(aug_ratio)

    def transform_1(self, item_seq, seq_len):
        """
        Parameters
        ----------
        item_seq: [batch_size, max_len]
        seq_len: [batch_size]

        Returns
        -------
        aug_item_seq: [batch_size, max_len]
        aug_seq_len: [batch_size]
        """
        dev = item_seq.device
        batch_size, max_len = item_seq.shape
        sample_size = math.ceil(max_len * self.aug_ratio)

        # get reordered index
        valid_pos_tensor = torch.arange(max_len).repeat(batch_size, 1).to(dev)
        valid_pos_tensor[item_seq == 0] = -1
        rand_index = torch.randperm(max_len).to(dev)
        rand_pos_tensor = valid_pos_tensor[:, rand_index]
        reordered_index = item_seq.clone()
        reordered_index[reordered_index > 0] = rand_pos_tensor[rand_pos_tensor > 0]

        # break off

        # sample repeat elements
        sample_prob = torch.ones_like(item_seq).float().to(dev)
        repeat_pos = torch.multinomial(sample_prob, num_samples=sample_size)
        sorted_repeat_pos, _ = torch.sort(repeat_pos, dim=-1)
        repeat_element = item_seq.gather(dim=-1, index=sorted_repeat_pos).long()

        # augmented item sequences
        padding_seq = torch.zeros((batch_size, sample_size)).to(dev)
        aug_item_seq = torch.cat([item_seq, padding_seq], dim=-1).long()  # [B, L + L']

        # get insert position mask of sampled item
        valid_pos_tensor = torch.arange(sample_size).unsqueeze(0).to(dev)
        ele_insert_pos = sorted_repeat_pos + valid_pos_tensor
        insert_mask = torch.zeros_like(aug_item_seq).to(item_seq)
        insert_mask = insert_mask.scatter(dim=-1, index=ele_insert_pos, value=1).bool()

        # set elements
        aug_item_seq[insert_mask] = repeat_element.flatten()
        aug_item_seq[~insert_mask] = item_seq.flatten()

        # slice
        full_seq_size = (seq_len == max_len).bool().sum()
        new_seq_len = (aug_item_seq > 0).sum(-1)
        _, sorted_idx = torch.sort(new_seq_len, dim=0, descending=True)
        _, restore_idx = torch.sort(sorted_idx, dim=0)

        sorted_aug_seq = aug_item_seq[sorted_idx]
        full_aug_seq = sorted_aug_seq[:full_seq_size]
        full_aug_seq = full_aug_seq[:, -max_len:]
        non_full_aug_seq = sorted_aug_seq[full_seq_size:]
        non_full_aug_seq = non_full_aug_seq[:, :max_len]
        aug_item_seq = torch.cat([full_aug_seq, non_full_aug_seq], dim=0)

        # restore position
        aug_item_seq = aug_item_seq[restore_idx]
        aug_seq_len = (aug_item_seq > 0).bool().sum(-1)

        return aug_item_seq, aug_seq_len

    def transform(self, item_seq, seq_len):
        """
        Parameters
        ----------
        item_seq: [batch_size, max_len]
        seq_len: [batch_size]

        Returns
        -------
        aug_item_seq: [batch_size, max_len]
        aug_seq_len: [batch_size]
        """
        dev = item_seq.device
        batch_size, max_len = item_seq.shape
        sample_size = int(item_seq.size(-1) * self.aug_ratio)

        # sample repeat elements
        sample_prob = torch.ones_like(item_seq).float().to(dev)
        repeat_pos = torch.multinomial(sample_prob, num_samples=sample_size)
        sorted_repeat_pos, _ = torch.sort(repeat_pos, dim=-1)
        repeat_element = item_seq.gather(dim=-1, index=sorted_repeat_pos).long()

        # augmented item sequences
        padding_seq = torch.zeros((batch_size, sample_size)).to(dev)
        aug_item_seq = torch.cat([item_seq, padding_seq], dim=-1).long()  # [B, L + L']

        # get insert position mask of sampled item
        position_tensor = torch.arange(sample_size).unsqueeze(0).to(dev)
        ele_insert_pos = sorted_repeat_pos + position_tensor
        insert_mask = torch.zeros_like(aug_item_seq).to(item_seq)
        insert_mask = insert_mask.scatter(dim=-1, index=ele_insert_pos, value=1).bool()

        # set elements
        aug_item_seq[insert_mask] = repeat_element.flatten()
        aug_item_seq[~insert_mask] = item_seq.flatten()

        # slice
        full_seq_size = (seq_len == max_len).bool().sum()
        new_seq_len = (aug_item_seq > 0).sum(-1)
        _, sorted_idx = torch.sort(new_seq_len, dim=0, descending=True)
        _, restore_idx = torch.sort(sorted_idx, dim=0)

        sorted_aug_seq = aug_item_seq[sorted_idx]
        full_aug_seq = sorted_aug_seq[:full_seq_size]
        full_aug_seq = full_aug_seq[:, -max_len:]
        non_full_aug_seq = sorted_aug_seq[full_seq_size:]
        non_full_aug_seq = non_full_aug_seq[:, :max_len]
        aug_item_seq = torch.cat([full_aug_seq, non_full_aug_seq], dim=0)

        # restore position
        aug_item_seq = aug_item_seq[restore_idx]
        aug_seq_len = (aug_item_seq > 0).bool().sum(-1)

        return aug_item_seq, aug_seq_len


class DropAugmentor(AbstractDataAugmentor):
    """
    Torch version of item drop operation.
    """

    def __init__(self, aug_ratio):
        super(DropAugmentor, self).__init__(aug_ratio)

    def transform(self, item_seq, seq_len, drop_prob=None):
        """
        Parameters
        ----------
        item_seq: [batch_size, max_len]
        seq_len: [batch_size]
        drop_prob: [batch_size, max_len]

        Returns
        -------
        aug_item_seq: [batch_size, max_len]
        aug_seq_len: [batch_size]
        """

        dev = item_seq.device
        batch_size, max_len = item_seq.shape
        drop_size = int(item_seq.size(-1) * self.aug_ratio)

        # sample drop item indices
        if drop_prob is None:
            drop_prob = torch.ones_like(item_seq).float().to(dev)
        drop_indices = torch.multinomial(drop_prob, num_samples=drop_size)  # [B, drop_size]

        # fill 0 items
        row_dropped_item_seq = item_seq.scatter(-1, drop_indices, 0).long()
        valid_item_mask = (row_dropped_item_seq > 0).bool()
        dropped_seq_len = valid_item_mask.sum(-1)  # [B]
        position_tensor = torch.arange(max_len).repeat(batch_size, 1).to(dev)  # [B, L]
        valid_pos_mask = (position_tensor < dropped_seq_len.unsqueeze(-1)).bool()

        # post-process
        dropped_item_seq = torch.zeros_like(item_seq).to(dev)
        dropped_item_seq[valid_pos_mask] = row_dropped_item_seq[valid_item_mask]

        # avoid all 0 item
        empty_seq_mask = (dropped_seq_len == 0).bool()
        empty_seq_mask = empty_seq_mask.unsqueeze(-1).repeat(1, max_len)
        empty_seq_mask[:, 1:] = 0
        dropped_item_seq[empty_seq_mask] = item_seq[empty_seq_mask]
        dropped_seq_len = (dropped_item_seq > 0).sum(-1)  # [B]

        return dropped_item_seq, dropped_seq_len


class CauseCropAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio):
        super(CauseCropAugmentor, self).__init__(aug_ratio)

    def transform(self, item_seq, seq_len, critical_mask=None):
        """
        :param item_seq: torch.LongTensor, [batch, max_len]
        :param seq_len: torch.LongTensor, [batch]
        :return: aug_seq: torch.LongTensor, [batch, max_len]
        """
        max_len = item_seq.size(-1)
        aug_seq_len = torch.ceil(seq_len * self.aug_ratio).long()
        # get start index
        index = torch.arange(max_len, device=seq_len.device)
        index = index.expand_as(item_seq)
        up_bound = (seq_len - aug_seq_len).unsqueeze(-1)
        prob = torch.zeros_like(item_seq, device=seq_len.device).float()
        prob[index <= up_bound] = 1.
        start_index = torch.multinomial(prob, 1)
        # item indices in subsequence
        gather_index = torch.arange(max_len, device=seq_len.device)
        gather_index = gather_index.expand_as(item_seq)
        gather_index = gather_index + start_index
        max_seq_len = aug_seq_len.unsqueeze(-1)
        gather_index[index >= max_seq_len] = 0
        # augmented subsequence
        aug_seq = torch.gather(item_seq, -1, gather_index).long()
        aug_seq[index >= max_seq_len] = 0

        return aug_seq, aug_seq_len


class CauseReorderAugmentor(AbstractDataAugmentor):
    """
    Torch version.
    """

    def __init__(self, aug_ratio):
        super(CauseReorderAugmentor, self).__init__(aug_ratio)

    def transform(self, item_seq, seq_len):
        """
        Parameters
        ----------
        item_seq: [batch_size, max_len]
        seq_len: [batch_size]

        Returns
        -------
        aug_item_seq: [batch_size, max_len]
        aug_seq_len: [batch_size]
        """
        dev = item_seq.device
        batch_size, max_len = item_seq.shape

        # get start position
        reorder_size = (seq_len * self.aug_ratio).ceil().long().unsqueeze(-1)  # [B, 1]
        position_tensor = torch.arange(max_len).repeat(batch_size, 1).to(dev)  # [B, L]
        sample_prob = (position_tensor <= seq_len.unsqueeze(-1) - reorder_size).bool().float()
        start_index = torch.multinomial(sample_prob, num_samples=1)  # [B, 1]

        # get reorder item mask
        reorder_item_mask = (start_index <= position_tensor) & (position_tensor < start_index + reorder_size)

        # reorder operation
        tmp_reorder_tensor = torch.zeros_like(item_seq).long().to(dev)
        tmp_reorder_tensor[reorder_item_mask] = item_seq[reorder_item_mask]
        rand_index = torch.randperm(max_len)
        tmp_reorder_tensor = tmp_reorder_tensor[:, rand_index]

        # put reordered items back
        aug_item_seq = item_seq.clone()
        aug_item_seq[reorder_item_mask] = tmp_reorder_tensor[tmp_reorder_tensor > 0]

        return aug_item_seq, seq_len


class Crop(object):
    """Randomly crop a subseq from the original sequence"""

    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)

        # # add length constraints
        # if len(copied_sequence) < 5:
        #     return copied_sequence

        sub_seq_length = int(self.tao * len(copied_sequence))
        # randint generate int x in range: a <= x <= b
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length)
        if sub_seq_length < 1:
            return [copied_sequence[min(start_index, len(sequence) - 1)]]
        else:
            cropped_seq = copied_sequence[start_index:start_index + sub_seq_length]
            return cropped_seq


class Mask(object):
    """Randomly mask k items given a sequence"""

    def __init__(self, gamma=0.7, mask_id=0):
        self.gamma = gamma
        self.mask_id = mask_id

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)

        # # add length constraints
        # if len(copied_sequence) < 5:
        #     return copied_sequence

        mask_nums = int(self.gamma * len(copied_sequence))
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)
        for idx in mask_idx:
            copied_sequence[idx] = self.mask_id
        return copied_sequence


class Reorder(object):
    """Randomly shuffle a continuous sub-sequence"""

    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)

        # # add length constraints
        # if len(copied_sequence) < 5:
        #     return copied_sequence

        sub_seq_len = int(self.beta * len(copied_sequence))
        start_index = random.randint(0, len(copied_sequence) - sub_seq_len)
        sub_seq = copied_sequence[start_index:start_index + sub_seq_len]
        random.shuffle(sub_seq)
        reordered_seq = copied_sequence[:start_index] + sub_seq + \
                        copied_sequence[start_index + sub_seq_len:]
        assert len(copied_sequence) == len(reordered_seq)
        return reordered_seq


class Insert(object):
    """Insert similar items every time call"""

    def __init__(self, item_similarity_model, insert_rate=0.4):
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.insert_rate = insert_rate

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        insert_nums = max(int(self.insert_rate * len(copied_sequence)), 1)
        insert_idx = random.sample([i for i in range(len(copied_sequence))], k=insert_nums)
        inserted_sequence = []
        for index, item in enumerate(copied_sequence):
            if index in insert_idx:
                top_k = 1
                if self.ensemble:
                    top_k_one = self.item_sim_model_1.most_similar(item,
                                                                   top_k=top_k, with_score=True)
                    top_k_two = self.item_sim_model_2.most_similar(item,
                                                                   top_k=top_k, with_score=True)
                    inserted_sequence += self._ensmeble_sim_models(top_k_one, top_k_two)
                else:
                    inserted_sequence += self.item_similarity_model.most_similar(item,
                                                                                 top_k=top_k)
            inserted_sequence += [item]

        return inserted_sequence

    def _ensmeble_sim_models(self, top_k_one, top_k_two):
        """
        Inputs
            top_k_one: [(top-1-item, top-1-score), ..., (top-k-item, top-k-score)]
            top_k_two: [(top-1-item, top-1-score), ..., (top-k-item, top-k-score)]
        Returns
            selected_item: scalar
        """
        if top_k_one[0][1] >= top_k_two[0][1]:
            return [top_k_one[0][0]]
        else:
            return [top_k_two[0][0]]


class Substitute(object):
    """Substitute with similar items"""

    def __init__(self, item_similarity_model, substitute_rate=0.1):
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.substitute_rate = substitute_rate

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        substitute_nums = max(int(self.substitute_rate * len(copied_sequence)), 1)
        substitute_idx = random.sample([i for i in range(len(copied_sequence))], k=substitute_nums)
        inserted_sequence = []
        for index in substitute_idx:
            if self.ensemble:
                top_k_one = self.item_sim_model_1.most_similar(copied_sequence[index],
                                                               with_score=True)
                top_k_two = self.item_sim_model_2.most_similar(copied_sequence[index],
                                                               with_score=True)
                substitute_items = _ensmeble_sim_models(top_k_one, top_k_two)
                copied_sequence[index] = substitute_items[0]
            else:
                copied_sequence[index] = copied_sequence[index] = \
                    self.item_similarity_model.most_similar(copied_sequence[index])[0]
        return copied_sequence


class Repeat(object):
    """Randomly repeat p% of items in sequence"""

    def __init__(self, p=0.2, min_rep_size=1):
        self.p = p  # max repeat ratio
        self.min_rep_size = min_rep_size

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        max_repeat_nums = math.ceil(self.p * len(copied_sequence))
        repeat_nums = \
            random.sample([i for i in range(self.min_rep_size, max(self.min_rep_size, max_repeat_nums) + 1)], k=1)[0]
        repeat_idx = random.sample([i for i in range(len(copied_sequence))], k=repeat_nums)
        repeat_idx.sort()
        new_seq = []
        cur_idx = 0
        for i, item in enumerate(copied_sequence):
            new_seq.append(item)
            if cur_idx < len(repeat_idx) and i == repeat_idx[cur_idx]:
                new_seq.append(item)
                cur_idx += 1
        return new_seq


class Drop(object):
    """Randomly repeat p% of items in sequence"""

    def __init__(self, p=0.2):
        self.p = p  # max repeat ratio

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        drop_num = math.floor(self.p * len(copied_sequence))
        drop_idx = random.sample([i for i in range(len(copied_sequence))], k=drop_num)
        drop_idx.sort()
        new_seq = []
        cur_idx = 0
        for i, item in enumerate(copied_sequence):
            if cur_idx < len(drop_idx) and i == drop_idx[cur_idx]:
                cur_idx += 1
                continue
            new_seq.append(item)
        return new_seq


class OfflineItemSimilarity:
    def __init__(self, itemCF_IUF):
        self.similarity_model = itemCF_IUF
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()

    def get_maximum_minimum_sim_scores(self):
        max_score, min_score = -1, 100
        for item in self.similarity_model.keys():
            for neig in self.similarity_model[item]:
                sim_score = self.similarity_model[item][neig]
                max_score = max(max_score, sim_score)
                min_score = min(min_score, sim_score)
        return max_score, min_score

    def most_similar(self, item, top_k=1, with_score=False):
        """
        Returns: top-k related items [(top1-item, score1),...,(topk-item, scorek)]
        """

        if int(item) in self.similarity_model:
            top_k_items_with_score = sorted(self.similarity_model[int(item)].items(), key=lambda x: x[1], \
                                            reverse=True)[0:top_k]
            if with_score:
                return list(
                    map(lambda x: (int(x[0]), (float(x[1]) - self.min_score) / (self.max_score - self.min_score)),
                        top_k_items_with_score))
            return list(map(lambda x: int(x[0]), top_k_items_with_score))
        else:
            item_list = list(self.similarity_model.keys())
            random_items = random.sample(item_list, k=top_k)
            if with_score:
                return list(map(lambda x: (int(x), 0.0), random_items))
            return list(map(lambda x: int(x), random_items))


class OnlineItemSimilarity:
    def __init__(self, item_size, embed_size):
        self.item_size = item_size
        self.cuda_condition = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        # initialized with 0, so the similarity score will be 0 before warm-up epoch
        # self.item_embeddings = torch.nn.Embedding(item_size, embed_size).to(self.device)
        # self.item_embeddings.weight.data.zero_()
        self.total_item_list = torch.tensor([i for i in range(self.item_size)],
                                            dtype=torch.long).to(self.device)
        # self.base_embedding_matrix = self.item_embeddings(self.total_item_list)
        # self.max_score, self.min_score = 1, 0

    def update_embedding_matrix(self, item_embeddings):
        self.item_embeddings = copy.deepcopy(item_embeddings)
        self.base_embedding_matrix = self.item_embeddings(self.total_item_list)
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()

    def get_maximum_minimum_sim_scores(self):
        max_score, min_score = -1, 100
        for item_idx in range(1, self.item_size):
            item_vector = self.item_embeddings(torch.tensor(item_idx).to(self.device)).view(-1, 1)
            item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)
            max_score = max(torch.max(item_similarity), max_score)
            min_score = min(torch.min(item_similarity), min_score)

        return max_score, min_score

    def most_similar(self, item_idx, top_k=1, with_score=False):

        item_idx = torch.tensor(item_idx, dtype=torch.long).to(self.device)
        item_vector = self.item_embeddings(item_idx).view(-1, 1)  # [D, 1]
        item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)  # [N, D] x [D, 1] = [N, 1]
        item_similarity = (item_similarity - self.min_score) / (self.max_score - self.min_score)  # normalization
        # remove item idx itself
        values, indices = item_similarity.topk(top_k + 1)
        if with_score:
            item_list = indices.tolist()
            score_list = values.tolist()
            if item_idx in item_list:
                idd = item_list.index(item_idx)
                item_list.remove(item_idx)
                score_list.pop(idd)
            return list(zip(item_list, score_list))
        item_list = indices.tolist()
        if item_idx in item_list:
            item_list.remove(item_idx)
        return item_list


class KGSubstitute():
    def __init__(self, substitute_ratio, kg_relation_dict, co_occurrence_dict):
        self.substitute_ratio = substitute_ratio
        self.kg_relation_dict = kg_relation_dict
        self.co_occurrence_dict = co_occurrence_dict

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        substitute_num = int(self.substitute_ratio * len(copied_item_seq))
        substitute_index = random.sample([i for i in range(len(copied_item_seq))], k=substitute_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            if index in substitute_index:
                # shifted_item = item - 1
                shifted_item = item
                substitute_candidates = self.kg_relation_dict[shifted_item]['s']  # s: substitute
                if len(substitute_candidates) > 0:  # if substitute items exist
                    substitute_frequency = self.co_occurrence_dict[shifted_item]['s']
                    substitute_item = np.random.choice(substitute_candidates, size=1, p=substitute_frequency)[0]
                    # shifted_substitute_item = substitute_item + 1
                    shifted_substitute_item = substitute_item
                    new_item_seq.append(shifted_substitute_item)
                else:
                    new_item_seq.append(item)
                    new_item_seq.append(item)  # Item-repeat
            else:
                new_item_seq.append(item)
        return new_item_seq


class KGInsert():
    def __init__(self, insert_ratio, kg_relation_dict, co_occurrence_dict):
        self.insert_ratio = insert_ratio
        self.kg_relation_dict = kg_relation_dict
        self.co_occurrence_dict = co_occurrence_dict

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        insert_num = int(self.insert_ratio * len(copied_item_seq))
        insert_index = random.sample([i for i in range(len(copied_item_seq))], k=insert_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            new_item_seq.append(item)
            if index in insert_index:
                # shifted_item = item - 1  # origin item id
                shifted_item = item
                insert_candidates = self.kg_relation_dict[shifted_item]['c']  # c: complement
                if len(insert_candidates) > 0:  # if complement items exist
                    insert_frequency = self.co_occurrence_dict[shifted_item]['c']
                    insert_item = np.random.choice(insert_candidates, size=1, p=insert_frequency)[0]
                    # shifted_insert_item = insert_item + 1
                    shifted_insert_item = insert_item
                    new_item_seq.append(shifted_insert_item)
                else:
                    new_item_seq.append(item)  # Item-repeat
        return new_item_seq


class KGInsert_Sole():
    def __init__(self, insert_ratio, kg_relation_dict, co_occurrence_dict=None):
        self.insert_ratio = insert_ratio
        self.kg_relation_dict = kg_relation_dict

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        insert_num = int(self.insert_ratio * len(copied_item_seq))
        insert_index = random.sample([i for i in range(len(copied_item_seq))], k=insert_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            new_item_seq.append(item)
            if index in insert_index:
                insert_candidates = self.kg_relation_dict[item]['c']  # c: complement
                if len(insert_candidates) > 0:  # if complement items exist
                    insert_item = np.random.choice(insert_candidates, size=1)[0]
                    new_item_seq.append(insert_item)
        return new_item_seq


class KGSubstitute_Sole():
    def __init__(self, substitute_ratio, kg_relation_dict):
        self.substitute_ratio = substitute_ratio
        self.kg_relation_dict = kg_relation_dict

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        substitute_num = int(self.substitute_ratio * len(copied_item_seq))
        substitute_index = random.sample([i for i in range(len(copied_item_seq))], k=substitute_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            if index in substitute_index:
                substitute_candidates = self.kg_relation_dict[item]['s']  # s: substitute
                if len(substitute_candidates) > 0:  # if substitute items exist
                    substitute_item = np.random.choice(substitute_candidates, size=1)[0]
                    new_item_seq.append(substitute_item)
                else:
                    new_item_seq.append(item)
            else:
                new_item_seq.append(item)
        return new_item_seq


class KGInsert_Sole_Uni():
    def __init__(self, insert_ratio, k_hop_neighbor):
        self.insert_ratio = insert_ratio
        self.k_hop_neighbor = k_hop_neighbor

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        insert_num = int(self.insert_ratio * len(copied_item_seq))
        insert_index = random.sample([i for i in range(len(copied_item_seq))], k=insert_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            new_item_seq.append(item)
            if index in insert_index:
                insert_candidates = self.k_hop_neighbor[item]
                if len(insert_candidates) > 0:
                    insert_item = np.random.choice(insert_candidates, size=1)[0]
                    new_item_seq.append(insert_item)
        return new_item_seq


class KGSubstitute_Sole_Uni():
    def __init__(self, substitute_ratio, k_hop_neighbor):
        self.substitute_ratio = substitute_ratio
        self.k_hop_neighbor = k_hop_neighbor

    def __call__(self, item_seq):
        copied_item_seq = copy.deepcopy(item_seq)
        substitute_num = int(self.substitute_ratio * len(copied_item_seq))
        substitute_index = random.sample([i for i in range(len(copied_item_seq))], k=substitute_num)
        new_item_seq = []
        for index, item in enumerate(copied_item_seq):
            if item == 0:
                break
            if index in substitute_index:
                substitute_candidates = self.k_hop_neighbor[item]
                if len(substitute_candidates) > 0:
                    substitute_item = np.random.choice(substitute_candidates, size=1)[0]
                    new_item_seq.append(substitute_item)
                else:
                    new_item_seq.append(item)
            else:
                new_item_seq.append(item)
        return new_item_seq


AUGMENTATIONS = {'crop': Crop, 'mask': Mask, 'reorder': Reorder, 'repeat': Repeat, 'drop': Drop}

if __name__ == '__main__':
    repeat_augmentor = RepeatAugmentor(aug_ratio=0.5)
    reorder_augmentor = ReorderAugmentor(aug_ratio=0.5)
    mask_augmentor = MaskAugmentor(aug_ratio=0.5)
    crop_augmentor = CropAugmentor(aug_ratio=0.7)
    drop_augmentor = DropAugmentor(aug_ratio=0.5)

    item_seq = torch.tensor([[1, 3, 5, 6, 7, 8, 6, 34, 21, 22],
                             [ 0, 0, 0, 0, 0, 1, 3, 5, 6, 7],
                             [0, 0, 0, 0, 9, 3, 25, 6, 7, 88],
                             [ 0, 0, 0, 0, 0, 0, 0, 11, 23, 65],
                             [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,]])
    # item_seq[1:, -5:] = 0
    seq_len = (item_seq > 0).bool().sum(-1)

    print(item_seq)
    print(seq_len)

    # aug_item_seq, aug_seq_len = reorder_augmentor.transform(item_seq, seq_len)
    #
    # print(aug_item_seq)
    # print(aug_seq_len)
    #
    # aug_item_seq_2, aug_seq_len_2 = repeat_augmentor.transform(aug_item_seq, aug_seq_len)
    #
    # print(aug_item_seq_2)
    # print(aug_seq_len_2)
    sample_prob = torch.tensor([0, 0, 1, 0, 1, 1, 1, 1, 1, 1]).expand(5, -1).float()
    out = reorder_augmentor.transform(item_seq, seq_len)
    print(out)

    # drop_augmentor = Drop(p=0.5)
    # item_seq = [i for i in range(10)]
    # new_seq = drop_augmentor(item_seq)
    # print(new_seq)
