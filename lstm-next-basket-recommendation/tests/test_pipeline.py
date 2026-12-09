"""Small synthetic regression tests: no Instacart archive or large model file needed."""
import sys
import unittest
from pathlib import Path
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from preprocess import create_next_basket_samples,split_train_test
from train_eval import (build_product_mapping,BasketDataset,LSTMBasketRecommender,
                        evaluate_baskets,build_repeat_scores_from_histories)
from experiment_report import read_experiment_results


class NextBasketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baskets=pd.DataFrame([
            (1,101,1,[2,3]), (1,102,2,[2,4]), (1,103,3,[2,5]),
            (2,201,1,[3,6]), (2,202,2,[3,7]), (2,203,3,[3,8]),
        ],columns=["user_id","order_id","order_number","basket"])
        cls.samples=create_next_basket_samples(baskets,max_input_length=5)
        cls.train,cls.test=split_train_test(cls.samples)

    def test_no_future_target_leakage_in_history(self):
        for user in self.samples.user_id.unique():
            rows=self.samples[self.samples.user_id==user].sort_values("sample_order")
            for _,row in rows.iterrows():
                history=set(row.full_purchase_history)
                target=set(row.target_basket)
                self.assertTrue(all(value in history or value==0 for value in row.input_sequence))
                # The unique new item in each target basket was not yet purchased.
                self.assertTrue(len(target-history)>0)

    def test_hold_out_last_basket_per_user(self):
        self.assertEqual(len(self.test),2)
        self.assertEqual(len(self.train),2)
        self.assertEqual(set(self.test.user_id),{1,2})
        self.assertTrue(all(len(x)==5 for x in self.samples.input_sequence))

    def test_basket_multi_hot_and_model_shape(self):
        mapping=build_product_mapping(self.train)
        dataset=BasketDataset(self.train,mapping)
        x,y=dataset[0]
        self.assertEqual(x.shape,(5,))
        self.assertEqual(y.shape,(len(mapping)+1,))
        self.assertEqual(int(y.sum()),len(set(self.train.iloc[0].target_basket)))
        model=LSTMBasketRecommender(len(mapping)+1,embedding_dim=8,hidden_dim=12)
        with torch.no_grad():
            result=model(x.unsqueeze(0))
        self.assertEqual(result.shape,(1,len(mapping)+1))

    def test_repeat_score_normalization(self):
        mapping={2:1,3:2,4:3}
        scores=build_repeat_scores_from_histories([[2,2,3,4],[]],mapping,4,torch.device("cpu"))
        self.assertEqual(scores.shape,(2,4))
        self.assertAlmostEqual(float(scores[0,1]),1)
        self.assertAlmostEqual(float(scores[0,2]),0.5)
        self.assertAlmostEqual(float(scores[1].sum()),0)

    def test_basket_metrics_known_example(self):
        observed=evaluate_baskets([[1,2,4]], [{1,3}], [{1}], [{3}])
        self.assertAlmostEqual(observed["Basket_Recall@10"],0.5)
        self.assertAlmostEqual(observed["Basket_HitRate@10"],1.0)
        self.assertAlmostEqual(observed["Repeat_Recall@10"],1.0)
        self.assertAlmostEqual(observed["NewItem_Recall@10"],0.0)

    def test_published_benchmark_is_valid(self):
        frame=read_experiment_results()
        self.assertEqual(len(frame),4)
        scores=frame.set_index("Model")["Basket_Recall@10"]
        self.assertGreater(scores["User-wise Popularity"],scores["LSTM + Repeat Signal"])
        self.assertGreater(scores["LSTM + Repeat Signal"],scores["LSTM"])


if __name__=="__main__":
    unittest.main()
