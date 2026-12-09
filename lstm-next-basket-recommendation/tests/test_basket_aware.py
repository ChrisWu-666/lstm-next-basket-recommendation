"""Unit checks for the untrained basket-aware architecture prototype."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from basket_aware import pad_basket_histories,BasketAwareLSTM,multi_hot_targets

class BasketAwareTests(unittest.TestCase):
    def test_history_preserves_order_and_padding(self):
        x=pad_basket_histories([[[2,3],[4]],[[5,6,7]]],basket_count=3,basket_width=2)
        self.assertEqual(x.shape,(2,3,2))
        self.assertEqual(x[0].tolist(),[[0,0],[2,3],[0,4]])
        self.assertEqual(x[1].tolist(),[[0,0],[0,0],[6,7]])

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
