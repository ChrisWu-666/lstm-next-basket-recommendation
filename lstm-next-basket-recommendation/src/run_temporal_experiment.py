"""Optional NEW experiment: chronological validation and test evaluation.

Requires the original Instacart archive on your own computer.
Nothing in the published results.csv is overwritten.

Example:
 python src/run_temporal_experiment.py --zip-path data/instacart.zip --max-users 2000 --epochs 3
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from preprocess import (load_instacart, unzip_dataset, build_user_baskets,
                        create_next_basket_samples, MAX_INPUT_LENGTH)
from train_eval import (BasketDataset, LSTMBasketRecommender,
                        build_product_mapping, build_evaluation_targets,
                        global_popularity_recommendations,
                        user_wise_popularity_recommendations,
                        build_repeat_scores_from_histories, calculate_positive_weights,
                        train_lstm, evaluate_baskets, parse_list)
from temporal_validation import (chronological_train_val_test,recall_at_k,
                                 precision_at_k,ndcg_at_k,catalog_coverage)
from basket_aware import BasketAwareLSTM, BasketHistoryDataset, attach_basket_histories

WEIGHTS=(0.0,0.25,0.5,1.0,2.0,4.0)


def predict_weight_grid(model, samples, mapping, loader, weights, top_k=10):
    """One model pass per batch, with all candidate weights scored on the SAME rows."""
    model.eval()
    all_predictions={float(w):[] for w in weights}
    history_iter=iter(samples["full_purchase_history"].map(parse_list).tolist())
    num_products=len(mapping)+1
    device=torch.device("cpu")
    with torch.no_grad():
        for sequences,_ in loader:
            n=len(sequences)
            history=[next(history_iter) for _ in range(n)]
            logits=model(sequences.to(device))
            repeat=build_repeat_scores_from_histories(history,mapping,num_products,device)
            for weight in weights:
                scores=logits+float(weight)*repeat
                scores[:,0]=float("-inf")
                ranking=torch.topk(scores,k=min(top_k,num_products-1),dim=1).indices.tolist()
                all_predictions[float(weight)].extend(ranking)
    return all_predictions


def evaluate_predictions(name,predictions,targets,known_catalog_size,k):
    actual,repeat,new=targets
    result={"Model":name,**evaluate_baskets(predictions,actual,repeat,new)}
    result["Basket_Precision@10"]=precision_at_k(predictions,actual,k)
    result["Basket_NDCG@10"]=ndcg_at_k(predictions,actual,k)
    result["Catalog_Coverage@10"]=catalog_coverage(predictions,known_catalog_size,k)
    return result


def run(args):
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    data=Path(args.data_dir);out=Path(args.output_dir)/args.architecture
    out.mkdir(parents=True,exist_ok=True)
    unzip_dataset(Path(args.zip_path),data)
    orders,order_products=load_instacart(data)

    # IMPORTANT: no product-frequency filtering using future orders here.
    # Candidate vocabulary is built only AFTER the chronological split.
    baskets=build_user_baskets(orders,order_products,
                               max_users=args.max_users,min_product_frequency=1)
    samples=create_next_basket_samples(baskets,max_input_length=MAX_INPUT_LENGTH)
    if args.architecture=="basket":
        samples=attach_basket_histories(baskets,samples)
    train,val,test,split_stats=chronological_train_val_test(samples)
    mapping=build_product_mapping(train)
    num_products=len(mapping)+1
    if num_products<=10:
        raise ValueError("Training vocabulary too small for Top-10 recommendation")
    if args.architecture=="basket":
        dataset=lambda frame:BasketHistoryDataset(frame,mapping,args.basket_count,args.basket_width)
        model=BasketAwareLSTM(num_products,args.embedding_dim,args.hidden_dim)
    else:
        dataset=lambda frame:BasketDataset(frame,mapping)
        model=LSTMBasketRecommender(num_products,args.embedding_dim,args.hidden_dim)
    train_loader=DataLoader(dataset(train),batch_size=args.batch_size,shuffle=True)
    val_loader=DataLoader(dataset(val),batch_size=args.batch_size,shuffle=False)
    test_loader=DataLoader(dataset(test),batch_size=args.batch_size,shuffle=False)
    pos_weights=calculate_positive_weights(train,mapping)
    losses=train_lstm(model,train_loader,torch.device("cpu"),pos_weights,
                      epochs=args.epochs,learning_rate=args.learning_rate)
    pd.DataFrame({"epoch":range(1,len(losses)+1),"train_loss":losses}).to_csv(out/"loss.csv",index=False)

    val_targets=build_evaluation_targets(val,mapping)
    val_preds=predict_weight_grid(model,val,mapping,val_loader,WEIGHTS)
    rows=[]
    for weight,pred in val_preds.items():
        rows.append(evaluate_predictions(f"LSTM + repeat weight={weight:g}",pred,
                                         val_targets,num_products-1,args.top_k)|
                    {"weight":weight})
    validation=pd.DataFrame(rows)
    validation.to_csv(out/"validation_grid.csv",index=False)
    # Deterministic optimization. Never look at test results when selecting weight.
    selected=float(validation.sort_values(["Basket_Recall@10","Basket_NDCG@10","weight"],
                                           ascending=[False,False,True]).iloc[0]["weight"])

    # Test evaluated once using the validation-selected weight.
    test_targets=build_evaluation_targets(test,mapping)
    test_preds=predict_weight_grid(model,test,mapping,test_loader,(0.0,selected))
    global_pred=global_popularity_recommendations(train,len(test),mapping,top_k=args.top_k)
    user_pred=user_wise_popularity_recommendations(test,global_pred[0],mapping,top_k=args.top_k)
    methods=[
        ("Global Popularity",global_pred),
        ("User-wise Popularity",user_pred),
        ("LSTM",test_preds[0.0]),
        (f"LSTM + Repeat (validation weight {selected:g})",test_preds[selected]),
    ]
    scored=pd.DataFrame([evaluate_predictions(name,p,test_targets,num_products-1,args.top_k)
                         for name,p in methods])
    scored.to_csv(out/"test_results.csv",index=False)
    run_details={"architecture":args.architecture,
                 "basket_count":args.basket_count if args.architecture=="basket" else None,
                 "basket_width":args.basket_width if args.architecture=="basket" else None,
                 "protocol":"per-user penultimate validation, final test",
                 "dataset":"Instacart 2017 (provided locally)",
                 "vocabulary":"training examples only",
                 "max_users":args.max_users,"epochs":args.epochs,
                 "selected_repeat_weight":selected,"top_k":args.top_k,
                 "train_only_product_vocabulary":num_products-1,
                 "split":split_stats,
                 "note":"New experiment; NOT comparable to published results.csv without matching cohort, vocabulary and preprocessing."}
    (out/"protocol.json").write_text(json.dumps(run_details,indent=2),encoding="utf-8")
    print(json.dumps(run_details,indent=2))
    print(scored.to_string(index=False))


def cli():
    p=argparse.ArgumentParser()
    p.add_argument("--zip-path",default="data/instacart.zip")
    p.add_argument("--architecture",choices=["flat","basket"],default="flat")
    p.add_argument("--basket-count",type=int,default=10)
    p.add_argument("--basket-width",type=int,default=30)
    p.add_argument("--data-dir",default="data")
    p.add_argument("--output-dir",default="outputs/temporal_v2")
    p.add_argument("--max-users",type=int,default=2000)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--embedding-dim",type=int,default=64)
    p.add_argument("--hidden-dim",type=int,default=128)
    p.add_argument("--learning-rate",type=float,default=.001)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if (a.max_users<=0 or a.epochs<=0 or a.batch_size<=0 or a.top_k!=10
        or a.basket_count<=0 or a.basket_width<=0):
        p.error("max-users, epochs, batch-size must be positive; only Top-10 is supported")
    return a


if __name__=="__main__":
    run(cli())
