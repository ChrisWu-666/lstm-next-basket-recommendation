"""Smoke test: validation-only training and best epoch restoration."""
import sys
import unittest
from pathlib import Path
import torch
import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from train_eval import (BasketDataset,LSTMBasketRecommender,
                        build_product_mapping, calculate_positive_weights)
from run_temporal_experiment import fit_with_validation


class TrainingSelectionTests(unittest.TestCase):
    def test_training_and_checkpoint_selection(self):
        rows=[]
        for user in [1,2,3]:
            for event in range(4):
                rows.append({
                    "user_id":user,
                    "input_sequence":[0,0,1+user,2+event],
                    "full_purchase_history":[1+user,2+event],
                    "target_basket":[2+event,5+user],
                })
        frame=pd.DataFrame(rows)
        train=frame.iloc[0::2].reset_index(drop=True)
        val=frame.iloc[1::2].reset_index(drop=True)
        mapping=build_product_mapping(train)
        model=LSTMBasketRecommender(len(mapping)+1,embedding_dim=4,hidden_dim=8)
        train_loader=DataLoader(BasketDataset(train,mapping),batch_size=3,shuffle=False)
        val_loader=DataLoader(BasketDataset(val,mapping),batch_size=3,shuffle=False)
        weights=calculate_positive_weights(train,mapping)
        trained,epoch,repeat,log=fit_with_validation(
            model,train_loader,val_loader,val,mapping,weights,
            epochs=2,learning_rate=.001,patience=1,
            weights=(0.,1.),top_k=3,device=torch.device("cpu"))
        self.assertGreaterEqual(epoch,1)
        self.assertLessEqual(epoch,2)
        self.assertIn(repeat,(0.,1.))
        self.assertTrue(set(["epoch","train_loss","validation_recall","validation_ndcg"]).issubset(log.columns))
        with torch.no_grad():
            predictions=trained(torch.tensor([[0,0,1,2]],dtype=torch.long))
        self.assertEqual(predictions.shape,(1,len(mapping)+1))

if __name__=="__main__":
    unittest.main()
