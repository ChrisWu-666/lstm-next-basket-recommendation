import unittest
from phase5_engine import NextBasketEngine
from diagnostics import history_diagnostics

class InputDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=NextBasketEngine()
        cls.known=next(iter(cls.engine.mapping))

    def test_unknown_history_is_explicit_fallback(self):
        r=self.engine.recommend([[999999999]])
        self.assertTrue(r['input_diagnostics']['cold_start_fallback'])
        self.assertEqual(r['input_diagnostics']['known_product_event_fraction'],0)
        self.assertEqual(len(r['recommendations']),10)
        self.assertEqual(len({item['product_id'] for item in r['recommendations']}),10)

    def test_empty_previous_orders(self):
        r=self.engine.recommend([[],[]])
        self.assertTrue(r['input_diagnostics']['cold_start_fallback'])

    def test_recognized_and_unknown_events(self):
        obs=history_diagnostics([[self.known, 999999999]],self.engine.mapping)
        self.assertEqual(obs['known_product_events'],1)
        self.assertEqual(obs['known_product_event_fraction'],0.5)
        self.assertFalse(obs['cold_start_fallback'])

    def test_recent_history_window(self):
        obs=history_diagnostics([[999999999] for _ in range(5)]+[[self.known]],self.engine.mapping)
        self.assertEqual(obs['history_basket_count'],6)
        self.assertEqual(obs['used_history_basket_count'],5)
        self.assertEqual(obs['known_product_event_fraction'],.2)

if __name__=='__main__':unittest.main()
