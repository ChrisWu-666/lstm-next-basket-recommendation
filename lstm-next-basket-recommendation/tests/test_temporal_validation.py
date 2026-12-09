"""Tests for temporal splits, ranking metrics, and validation-only tuning."""
import sys
import unittest
from pathlib import Path
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from temporal_validation import (chronological_train_val_test, recall_at_k,
  precision_at_k, ndcg_at_k, catalog_coverage, choose_repeat_weight)


class TemporalValidationTests(unittest.TestCase):
    def test_chronological_split_and_excluded_users(self):
        rows=[]
        for user,n in ((1,4),(2,3),(3,2)):
            for order in range(n):
                rows.append({"user_id":user,"sample_order":order,
                    "input_sequence":[1,2],"full_purchase_history":[1,2],
                    "target_basket":[order+2]})
        frame=pd.DataFrame(rows)
        train,val,test,stats=chronological_train_val_test(frame)
        self.assertEqual(stats["users_retained"],2)
        self.assertEqual(stats["excluded_users"],1)
        self.assertEqual(len(train),3)
        self.assertEqual(len(val),2)
        self.assertEqual(len(test),2)
        for user in (1,2):
            tr=train[train.user_id==user].sample_order.max()
            va=val[val.user_id==user].sample_order.iloc[0]
            te=test[test.user_id==user].sample_order.iloc[0]
            self.assertLess(tr,va)
            self.assertLess(va,te)

    def test_incomplete_history_rejected(self):
        frame=pd.DataFrame({"user_id":[1,1],"sample_order":[1,2],
            "input_sequence":[[1],[2]],"full_purchase_history":[[1],[2]],
            "target_basket":[[2],[3]]})
        with self.assertRaises(ValueError):
            chronological_train_val_test(frame)

    def test_known_ranking_values(self):
        predicted=[[3,2,1,4],[1,4,3,2]]
        target=[{2,3},{4}]
        self.assertAlmostEqual(recall_at_k(predicted,target,k=2),1.0)
        self.assertAlmostEqual(precision_at_k(predicted,target,k=2),0.75)
        expected=(1.0+(1/1.584962500721156))/2
        self.assertAlmostEqual(ndcg_at_k(predicted,target,k=2),expected)
        self.assertAlmostEqual(catalog_coverage(predicted,4,k=2),0.75)

    def test_select_weight_only_from_supplied_validation(self):
        logits=torch.tensor([[0.,1.,0.5],[0.,0.9,0.1]])
        repeat=torch.tensor([[0.,0.,1.],[0.,1.,0.]])
        best,table=choose_repeat_weight(logits,repeat,[{2},{1}],
                                        candidates=[0.,1.],k=1)
        self.assertEqual(best,1.0)
        self.assertEqual(len(table),2)

if __name__=="__main__":
    unittest.main()
