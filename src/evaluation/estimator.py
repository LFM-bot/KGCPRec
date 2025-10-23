import re

import numpy as np
import torch
from tqdm import tqdm
from src.evaluation.metrics import Metric, get_full_sort_score
from src.utils.utils import tensor_to_device


class Estimator:
    def __init__(self, config):
        self.popularity = None
        self.config = config
        self.metrics = config.metric
        self.k_list = config.k
        self.dev = config.device
        self.metric_res_dict = {}
        self.eval_loss = 0.
        self.max_k = max(self.k_list)
        self.split_type = config.split_type
        self.eval_mode = config.eval_mode
        self.mask_history = config.mask_history
        self.test_device = config.test_device
        self.neg_size = 0
        if self.eval_mode != 'full':
            self.neg_size = int(re.findall(r'\d+', self.eval_mode)[0])
            self.eval_mode = self.eval_mode[:3]
        self._reset_metrics()

    def _reset_metrics(self):
        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] = 0.
        self.eval_loss = 0.

    def load_item_popularity(self, pop):
        self.popularity = torch.tensor(pop, dtype=torch.float, device=self.dev)

    @torch.no_grad()
    def evaluate(self, eval_loader, model):
        if self.test_device == 'cpu':
            return self.evaluate_on_cpu(eval_loader, model)
        return self.evaluate_on_gpu(eval_loader, model)

    @torch.no_grad()
    def test(self, eval_loader, model):
        if self.test_device == 'cpu':
            return self.test_on_cpu(eval_loader, model)
        return self.test_on_gpu(eval_loader, model)

    @torch.no_grad()
    def evaluate_on_gpu(self, eval_loader, model):
        model.eval()
        self._reset_metrics()

        eval_sample_size = len(eval_loader.dataset)
        eval_iter = tqdm(enumerate(eval_loader), total=len(eval_loader))
        eval_iter.set_description(f'do evaluation...')
        for _, batch_dict in eval_iter:
            tensor_to_device(batch_dict, self.dev)
            logits = model(batch_dict)
            model_loss = model.get_loss(batch_dict, logits)
            logits = self.neg_sample_select(batch_dict, logits)
            self.calc_metrics(logits, batch_dict['target'])
            self.eval_loss += model_loss.item()

        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] /= float(eval_sample_size)

        eval_loss = self.eval_loss / float(len(eval_loader))

        return self.metric_res_dict, eval_loss

    @torch.no_grad()
    def evaluate_on_cpu(self, eval_loader, model):
        return self.test_on_cpu(eval_loader, model), 0.

    @torch.no_grad()
    def test_on_gpu(self, test_loader, model):
        model.eval()
        self._reset_metrics()

        test_sample_size = len(test_loader.dataset)
        test_iter = tqdm(enumerate(test_loader), total=len(test_loader))
        test_iter.set_description(f'do test...')
        for _, batch_dict in test_iter:
            tensor_to_device(batch_dict, self.dev)
            logits = model(batch_dict)
            logits = self.neg_sample_select(batch_dict, logits)
            self.calc_metrics(logits, batch_dict['target'])

        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] /= float(test_sample_size)
        return self.metric_res_dict

    @torch.no_grad()
    def test_on_cpu(self, eval_loader, model):
        model.eval()
        self._reset_metrics()

        eval_iter = tqdm(enumerate(eval_loader), total=len(eval_loader))
        eval_iter.set_description(f'do evaluation...')

        pred_list = None
        answer_list = None

        for i, batch_dict in eval_iter:
            tensor_to_device(batch_dict, self.dev)
            rating_pred = model(batch_dict)
            rating_pred = rating_pred.cpu().data.numpy().copy()

            if self.mask_history:
                item_history = batch_dict['item_seq']
                rating_pred[item_history > 0] = 0

            # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
            # argpartition T: O(n)  argsort O(nlogn)
            ind = np.argpartition(rating_pred, -50)[:, -50:]
            arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
            arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
            batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

            if i == 0:
                pred_list = batch_pred_list
                answer_list = batch_dict['target'].cpu().data.numpy()
            else:
                pred_list = np.append(pred_list, batch_pred_list, axis=0)
                answer_list = np.append(answer_list, batch_dict['target'].cpu().data.numpy(), axis=0)

        result = get_full_sort_score(answer_list, pred_list)

        for metric in self.metrics:
            for k in self.k_list:
                self.metric_res_dict[f'{metric}@{k}'] = result[f'{metric.lower()}@{k}']

        return self.metric_res_dict


    def calc_metrics(self, prediction, target):
        _, topk_index = torch.topk(prediction, self.max_k, -1)  # [batch, max_k]
        topk_socre = torch.gather(prediction, index=topk_index, dim=-1)
        idx_sorted = torch.argsort(topk_socre, dim=-1, descending=True)
        top_k_item_sorted = torch.gather(topk_index, index=idx_sorted, dim=-1)

        for metric in self.metrics:
            for k in self.k_list:
                score = getattr(Metric, f'{metric.upper()}')(top_k_item_sorted, target, k)
                self.metric_res_dict[f'{metric}@{k}'] += score

    def calc_metrics_(self, prediction, target):
        _, topk_index = torch.topk(prediction, self.max_k, -1)  # [batch, max_k]
        topk_socre = torch.gather(prediction, index=topk_index, dim=-1)
        idx_sorted = torch.argsort(topk_socre, dim=-1, descending=True)
        max_k_item_sorted = torch.gather(topk_index, index=idx_sorted, dim=-1)

        metric_res_dict = {}
        for metric in self.metrics:
            for k in self.k_list:
                score = getattr(Metric, f'{metric.upper()}')(max_k_item_sorted, target, k)
                metric_res_dict[f'{metric}@{k}'] += score

        return metric_res_dict

    def neg_sample_select(self, data_dict, prediction):
        if self.mask_history:
            item_seq = data_dict['item_seq']
            prediction = torch.scatter(prediction, -1, item_seq, -1e7)

        if self.eval_mode == 'full':
            return prediction

        item_seq, target = data_dict['item_seq'], data_dict['target']
        # sample negative items
        target = target.unsqueeze(-1)
        mask_item = torch.cat([item_seq, target], dim=-1)  # [batch, max_len + 1]

        if self.eval_mode == 'uni':
            sample_prob = torch.ones_like(prediction, device=self.dev) / prediction.size(-1)
        elif self.eval_mode == 'pop':
            if self.popularity.size(0) != prediction.size(-1):  # ignore mask item
                self.popularity = torch.cat([self.popularity, torch.zeros((1,)).to(self.dev)], -1)
            sample_prob = self.popularity.unsqueeze(0).repeat(prediction.size(0), 1)
        else:
            raise KeyError(f'Invalid eval_model: {self.eval_mode}! Choose from [full, popxxx, unixxx].')
        sample_prob = sample_prob.scatter(dim=-1, index=mask_item, value=0.)
        neg_item = torch.multinomial(sample_prob, self.neg_size)  # [batch, neg_size]

        # mask non-rank items
        rank_item = torch.cat([neg_item, target], dim=-1)  # [batch, neg_size + 1]
        mask = torch.ones_like(prediction, device=self.dev).bool()
        mask = mask.scatter(dim=-1, index=rank_item, value=False)
        masked_pred = torch.masked_fill(prediction, mask, 0.)

        return masked_pred


if __name__ == '__main__':
    a = torch.arange(0, 9).view(3, -1)
    mask = torch.ones_like(a).bool()
    mask[-1][-1] = False
    print(~mask)
    res = torch.masked_fill(a, mask, False)
    print(a)
    print(res)
