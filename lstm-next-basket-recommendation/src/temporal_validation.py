"""Leakage-aware, user-chronological experiment utilities.

These functions are opt-in for NEW experiment runs. They do not change the
published four-model benchmark in outputs/results.csv.
"""
from __future__ import annotations

from collections import Counter
import math
from typing import Sequence
import pandas as pd


def chronological_train_val_test(samples: pd.DataFrame):
    """Return (train,val,test,stats) with one validation and one test per eligible user.

    Requires >=3 NEXT-BASKET examples per user, corresponding to >=4 orders.
    Earlier examples are training; second-to-last is validation; last is test.
    Users with insufficient samples are excluded from this *evaluation cohort*.
    The same user may occur in all splits; this is temporal, NOT user-disjoint.
    """
    required={"user_id","sample_order","input_sequence","full_purchase_history","target_basket"}
    if not required.issubset(samples.columns):
        raise ValueError("Missing sample fields: "+", ".join(sorted(required-set(samples.columns))))
    if samples.duplicated(["user_id","sample_order"]).any():
        raise ValueError("Duplicate (user_id, sample_order) keys")
    ordered=samples.sort_values(["user_id","sample_order"]).copy()
    sizes=ordered.groupby("user_id")["sample_order"].transform("size")
    retained=ordered.loc[sizes>=3].copy()
    if retained.empty:
        raise ValueError("No users have at least three next-basket samples")
    # Cumcount from the end: 0 = final test, 1 = preceding validation.
    reverse_rank=retained.iloc[::-1].groupby("user_id").cumcount().iloc[::-1]
    test=retained.loc[reverse_rank==0].copy()
    val=retained.loc[reverse_rank==1].copy()
    train=retained.loc[reverse_rank>=2].copy()
    stats={"users_input":int(samples.user_id.nunique()),
           "users_retained":int(retained.user_id.nunique()),
           "excluded_users":int(samples.user_id.nunique()-retained.user_id.nunique()),
           "train_samples":len(train),"validation_samples":len(val),"test_samples":len(test)}
    # Preserve optional representation columns (e.g. history_baskets) without changing split logic.
    columns=list(samples.columns)
    return (train[columns].reset_index(drop=True),
            val[columns].reset_index(drop=True),
            test[columns].reset_index(drop=True),stats)


def recall_at_k(recommendations: Sequence[Sequence[int]],
                targets: Sequence[set[int]], k:int=10)->float:
    """Macro-averaged Recall@K; empty targets excluded."""
    if k<1:raise ValueError("k must be positive")
    values=[len(set(p[:k]) & actual)/len(actual)
            for p,actual in zip(recommendations,targets) if actual]
    return sum(values)/len(values) if values else 0.0


def precision_at_k(recommendations: Sequence[Sequence[int]],
                   targets: Sequence[set[int]], k:int=10)->float:
    """Macro Precision@K, with exactly K recommendation slots as denominator."""
    if k<1:raise ValueError("k must be positive")
    values=[len(set(p[:k]) & actual)/k
            for p,actual in zip(recommendations,targets) if actual]
    return sum(values)/len(values) if values else 0.0


def ndcg_at_k(recommendations: Sequence[Sequence[int]],
              targets: Sequence[set[int]], k:int=10)->float:
    """Binary-relevance normalized discounted cumulative gain, excluding empty targets."""
    if k<1:raise ValueError("k must be positive")
    scores=[]
    for prediction,actual in zip(recommendations,targets):
        if not actual:continue
        seen=set()
        dcg=0.0
        for rank,item in enumerate(prediction[:k]):
            if item not in seen and item in actual:
                dcg+=1/math.log2(rank+2)
            seen.add(item)
        ideal=sum(1/math.log2(rank+2) for rank in range(min(k,len(actual))))
        scores.append(dcg/ideal)
    return sum(scores)/len(scores) if scores else 0.0


def catalog_coverage(recommendations: Sequence[Sequence[int]],
                     vocabulary_size:int, k:int=10)->float:
    """Fraction of candidate catalog appearing in Top-K recommendations."""
    if vocabulary_size<=0 or k<1:raise ValueError("invalid vocabulary or k")
    unique={p for row in recommendations for p in row[:k] if p!=0}
    return len(unique)/vocabulary_size


def choose_repeat_weight(
    validation_logits,
    validation_repeat,
    validation_targets: Sequence[set[int]],
    candidates: Sequence[float]=(0.0,0.25,0.5,1.0,2.0,4.0),
    k:int=10,
):
    """Select weight by validation Recall@K, with NDCG as tie-breaker.

    The test set MUST NOT be supplied here. Input tensors must share shape
    [num_validation_baskets, num_products] with column 0 for padding.
    """
    import torch
    if validation_logits.shape!=validation_repeat.shape:
        raise ValueError("Logit and repeat arrays must have identical shapes")
    if validation_logits.ndim!=2 or validation_logits.shape[0]!=len(validation_targets):
        raise ValueError("Shape and target count mismatch")
    if not candidates:raise ValueError("No candidate weights")
    if any(v<0 or not math.isfinite(v) for v in candidates):
        raise ValueError("Weights must be finite and nonnegative")
    rows=[]
    for weight in candidates:
        scores=validation_logits+float(weight)*validation_repeat
        scores=scores.clone()
        scores[:,0]=float("-inf")
        pred=torch.topk(scores,k=min(k,scores.shape[1]-1),dim=1).indices.tolist()
        rows.append({"repeat_weight":float(weight),
                     "validation_recall":recall_at_k(pred,validation_targets,k),
                     "validation_ndcg":ndcg_at_k(pred,validation_targets,k)})
    table=pd.DataFrame(rows)
    best=table.sort_values(["validation_recall","validation_ndcg","repeat_weight"],
                           ascending=[False,False,True]).iloc[0]
    return float(best.repeat_weight),table
