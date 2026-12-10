"""Recompute descriptive Phase 4 cohort slices from saved per-user Recall@10.

These are test-set diagnostics, NOT a procedure for hyperparameter selection.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE='Window-matched Popularity__recall'
MODEL='Two-stage HGB Reranker__recall'


def summarize(df,seed=20261211,n_boot=3000):
    required={BASE,MODEL,'repeat_fraction','basket_size','known_items'}
    missing=required-set(df.columns)
    if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
    groups={
        'All users':df,
        'Low repeat (<=25%)':df[df.repeat_fraction<=.25],
        'Mixed repeat (25-75%)':df[(df.repeat_fraction>.25)&(df.repeat_fraction<.75)],
        'High repeat (>=75%)':df[df.repeat_fraction>=.75],
        'No known test items':df[df.known_items==0],
        'At least one known test item':df[df.known_items>0],
        'Small baskets (<=5)':df[df.basket_size<=5],
        'Large baskets (>5)':df[df.basket_size>5],
    }
    out=[]
    for i,(label,subset) in enumerate(groups.items()):
        if len(subset)==0:continue
        base=subset[BASE].to_numpy(dtype=float)
        model=subset[MODEL].to_numpy(dtype=float)
        delta=model-base
        rng=np.random.default_rng(seed+i)
        bs=np.array([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(n_boot)])
        lo,hi=np.quantile(bs,[.025,.975]);mean=delta.mean()
        out.append({'segment':label,'users':len(subset),
                    'window_popularity_recall':base.mean(),'two_stage_recall':model.mean(),
                    'gain_pp':mean*100,'bootstrap_ci_low_pp':lo*100,
                    'bootstrap_ci_high_pp':hi*100})
    return pd.DataFrame(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--per-user',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    table=summarize(pd.read_csv(args.per_user))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(args.output,index=False)
    print(table.to_string(index=False))


if __name__=='__main__': main()
