"""Optional basket-aware model prototype.

Unlike the original flat-product LSTM, this preserves order/basket boundaries.
This module is NOT part of the published benchmark results: it needs training
and leakage-safe validation before performance claims can be made.
"""
from __future__ import annotations
from collections.abc import Sequence

import torch
from torch import nn


def pad_basket_histories(
    histories: Sequence[Sequence[Sequence[int]]],
    basket_count: int = 10,
    basket_width: int = 30,
) -> torch.Tensor:
    """Represent a batch of user histories as [B, T, I] product index tensors.

    Product index 0 is reserved for padding. Keep newest baskets, preserve
    chronology, and cap each basket's item count (latest added items retained).
    """
    if basket_count < 1 or basket_width < 1:
        raise ValueError("basket_count and basket_width must be positive")
    data=torch.zeros((len(histories),basket_count,basket_width),dtype=torch.long)
    for user_idx,history in enumerate(histories):
        for time_idx,basket in enumerate(history[-basket_count:],
                                         start=max(0,basket_count-len(history))):
            items=[int(item) for item in basket[-basket_width:] if int(item)>0]
            if items:
                data[user_idx,time_idx,-len(items):]=torch.tensor(items)
    return data


class BasketAwareLSTM(nn.Module):
    """Mean-pool product embeddings in each basket, then apply time-wise LSTM.

    This is a *basket-boundary preserving* variant, not a published result.
    """
    def __init__(self,num_products:int,embedding_dim:int=64,hidden_dim:int=128):
        super().__init__()
        if num_products<2:
            raise ValueError("Need at least padding and one product")
        self.embedding=nn.Embedding(num_products,embedding_dim,padding_idx=0)
        self.lstm=nn.LSTM(embedding_dim,hidden_dim,batch_first=True)
        self.output=nn.Linear(hidden_dim,num_products)

    def forward(self,basket_histories:torch.Tensor)->torch.Tensor:
        if basket_histories.ndim!=3:
            raise ValueError("Expected tensor [batch, history_baskets, products_per_basket]")
        product_vectors=self.embedding(basket_histories)
        mask=(basket_histories!=0).unsqueeze(-1)
        summed=(product_vectors*mask).sum(dim=2)
        counts=mask.sum(dim=2).clamp(min=1)
        pooled=summed/counts
        _,(hidden,_)=self.lstm(pooled)
        return self.output(hidden[-1])


def multi_hot_targets(
    baskets:Sequence[Sequence[int]],
    num_products:int,
)->torch.Tensor:
    targets=torch.zeros((len(baskets),num_products),dtype=torch.float32)
    for i,basket in enumerate(baskets):
        known={int(p) for p in basket if 0<int(p)<num_products}
        if known:
            targets[i,list(known)]=1.0
    return targets


def attach_basket_histories(baskets, samples):
    """Join each next-basket sample to STRICTLY preceding complete order baskets.

    The original flattened input_sequence is retained for a matched baseline.
    """
    import pandas as pd
    required={"user_id","sample_order","target_basket"}
    if not required.issubset(samples.columns):
        raise ValueError("Missing required next-basket sample columns")
    histories={}
    for user,orders in baskets.groupby("user_id",sort=False):
        past=[]
        for order_index,basket in enumerate(orders.sort_values("order_number")["basket"]):
            if order_index>0:
                histories[(int(user),order_index)]=[list(row) for row in past]
            past.append(list(basket))
    result=samples.copy()
    pairs=list(zip(result.user_id.astype(int),result.sample_order.astype(int)))
    if any(key not in histories for key in pairs):
        raise ValueError("Could not reconstruct a history for every sample")
    result["history_baskets"]=[histories[key] for key in pairs]
    return result


class BasketHistoryDataset:
    """Same multi-label targets as BasketDataset; 3D basket-history input."""
    def __init__(self,samples,mapping,basket_count=10,basket_width=30):
        import ast
        from train_eval import BasketDataset
        from torch.utils.data import Dataset
        self.base=BasketDataset(samples,mapping)
        histories=[]
        for raw in samples["history_baskets"]:
            baskets=raw if isinstance(raw,list) else ast.literal_eval(str(raw))
            histories.append([[mapping.get(int(p),0) for p in basket] for basket in baskets])
        self.inputs=pad_basket_histories(histories,basket_count,basket_width)

    def __len__(self):
        return len(self.base)

    def __getitem__(self,index):
        _,target=self.base[index]
        return self.inputs[index],target
