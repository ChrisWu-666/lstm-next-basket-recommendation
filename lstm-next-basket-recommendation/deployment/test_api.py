import unittest
import sys
from pathlib import Path
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parent))
from api import api,engine

class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.client=TestClient(api)
    def test_health(self):
        r=self.client.get('/health');self.assertEqual(r.status_code,200);self.assertEqual(r.json()['catalog_size'],3000)
    def test_demo_recommendation(self):
        user=self.client.get('/demo-users').json()['user_ids'][0]
        a=self.client.get(f'/recommend/{user}');self.assertEqual(a.status_code,200)
        self.assertEqual(len(a.json()['recommendations']),10)
        self.assertEqual(len({x['product_id'] for x in a.json()['recommendations']}),10)
    def test_custom_same_as_demo(self):
        user=self.client.get('/demo-users').json()['user_ids'][0]
        a=self.client.get(f'/recommend/{user}').json()['recommendations']
        b=self.client.post('/recommend',json={'baskets':engine.demo[str(user)]}).json()['recommendations']
        self.assertEqual([x['product_id'] for x in a],[x['product_id'] for x in b])
    def test_validation(self):
        self.assertEqual(self.client.post('/recommend',json={'baskets':[[-2]]}).status_code,422)
        self.assertEqual(self.client.get('/recommend/99999999').status_code,404)
    def test_no_target_data(self):
        self.assertEqual(self.client.get('/protocol').status_code,200)

if __name__=='__main__':unittest.main()