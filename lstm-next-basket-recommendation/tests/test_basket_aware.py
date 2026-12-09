"""Unit checks for the untrained basket-aware architecture prototype."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from basket_aware import pad_basket_histories,BasketAwareLSTM,multi_hot_targets,attach_basket_histories,BasketHistoryDataset
from preprocess import create_next_basket_samples
from temporal_validation import chronological_train_val_test
from train_eval import build_product_mapping

class BasketAwareTests(unittest.TestCase):
    def test_history_preserves_order_and_padding(self):
        x=pad_basket_histories([[[2,3],[4]],[[5,6,7]]],basket_count=3,basket_width=2)
        self.assertEqual(x.shape,(2,3,2))
        self.assertEqual(x[0].tolist(),[[0,0],[2,3],[0,4]])
        self.assertEqual(x[1].tolist(),[[0,0],[0,0],[6,7]])

    def test_basket_histories_do_not_include_target(self):
        import pandas as pd
        baskets=pd.DataFrame([
            (1,1,[2,3]),(1,2,[4,5]),(1,3,[6]),(1,4,[7]),
            (2,1,[2]),(2,2,[3]),(2,3,[4]),(2,4,[5]),
        ],columns=["user_id","order_number","basket"])
        samples=create_next_basket_samples(baskets,max_input_length=5)
        annotated=attach_basket_histories(baskets,samples)
        train,val,test,_=chronological_train_val_test(annotated)
        self.assertIn("history_baskets",train.columns)
        self.assertEqual(annotated.iloc[0].history_baskets,[[2,3]])
        self.assertEqual(annotated.iloc[1].history_baskets,[[2,3],[4,5]])
        mapping=build_product_mapping(train)
        dataset=BasketHistoryDataset(val,mapping,basket_count=4,basket_width=3)
        seq,target=dataset[0]
        self.assertEqual(seq.shape,(4,3))
        self.assertEqual(target.shape,(len(mapping)+1,))

    def test_forward_and_backward(self):
        model=BasketAwareLSTM(num_products=12,embedding_dim=4,hidden_dim=6)
        histories=pad_basket_histories([[[2,3],[4]],[[5,6]]],basket_count=3,basket_width=2)
        targets=multi_hot_targets([[4,7],[3,8]],num_products=12)
        self.assertEqual(targets.shape,(2,12))
        logits=model(histories)
        self.assertEqual(logits.shape,(2,12))
        loss=torch.nn.BCEWithLogitsLoss()(logits,targets)
        loss.backward()
        self.assertIsNotNone(model.embedding.weight.grad)

if __name__=="__main__":
    unittest.main()
