"""Synthetic integration test of the new optional experiment's ranking path."""
import sys
import unittest
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from preprocess import create_next_basket_samples
from temporal_validation import chronological_train_val_test
from train_eval import BasketDataset,LSTMBasketRecommender,build_product_mapping,build_evaluation_targets
from run_temporal_experiment import predict_weight_grid,evaluate_predictions

class TemporalRunnerTests(unittest.TestCase):
    def test_predict_scores_and_training_split(self):
        rows=[]
        for user in range(2):
            for order in range(5):
                rows.append({"user_id":user+1,"order_number":order+1,
                             "basket":[10+order,20+user]})
        baskets=pd.DataFrame(rows)
        samples=create_next_basket_samples(baskets,max_input_length=7)
        train,val,test,stats=chronological_train_val_test(samples)
        self.assertEqual(stats["train_samples"],4)
        self.assertEqual(stats["validation_samples"],2)
        self.assertEqual(stats["test_samples"],2)
        mapping=build_product_mapping(train)
        dataset=BasketDataset(val,mapping)
        loader=DataLoader(dataset,batch_size=2,shuffle=False)
        model=LSTMBasketRecommender(len(mapping)+1,embedding_dim=4,hidden_dim=6)
        preds=predict_weight_grid(model,val,mapping,loader,(0.,1.0),top_k=3)
        self.assertEqual(set(preds),{0.,1.})
        for weight in preds:
            self.assertEqual(len(preds[weight]),2)
            self.assertTrue(all(len(r)==3 and 0 not in r for r in preds[weight]))
        target=build_evaluation_targets(val,mapping)
        score=evaluate_predictions("synthetic",preds[0.],target,len(mapping),3)
        self.assertTrue(0<=score["Basket_NDCG@10"]<=1)
        self.assertTrue(0<=score["Basket_Recall@10"]<=1)

if __name__=="__main__":
    unittest.main()
