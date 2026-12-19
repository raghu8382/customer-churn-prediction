import unittest
import pandas as pd
from train import train,FEATURES
class ChurnTests(unittest.TestCase):
    def test_train_and_predict(self):
        d=pd.read_csv("customers.csv")
        model,metrics=train(d)
        self.assertEqual(metrics["test_rows"],40)
        self.assertTrue(0<=metrics["roc_auc"]<=1)
        p=model.predict_proba(d[FEATURES].iloc[:2])
        self.assertEqual(p.shape,(2,2))
        self.assertAlmostEqual(p[0].sum(),1)
    def test_one_class(self):
        d=pd.read_csv("customers.csv");d["churn"]=0
        with self.assertRaises(ValueError): train(d)
