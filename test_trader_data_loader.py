import unittest
import os
import json
import pandas as pd
from trader_data_loader import load_profiles, load_ic_weights

class TestTraderDataLoader(unittest.TestCase):
    def setUp(self):
        self.test_prof_dir = "test_profiles"
        os.makedirs(self.test_prof_dir, exist_ok=True)
        self.sample_profile = {"handle": "test_trader", "capabilities_used": []}
        with open(os.path.join(self.test_prof_dir, "test_trader.json"), "w") as f:
            json.dump(self.sample_profile, f)
            
        self.test_ic_path = "test_ic.csv"
        df = pd.DataFrame([{"handle": "test_trader", "ic_30d": 0.1}])
        df.to_csv(self.test_ic_path, index=False)

    def tearDown(self):
        if os.path.exists(os.path.join(self.test_prof_dir, "test_trader.json")):
            os.remove(os.path.join(self.test_prof_dir, "test_trader.json"))
        if os.path.exists(self.test_prof_dir):
            os.rmdir(self.test_prof_dir)
        if os.path.exists(self.test_ic_path):
            os.remove(self.test_ic_path)

    def test_load_profiles(self):
        profiles = load_profiles(self.test_prof_dir)
        self.assertIn("test_trader", profiles)
        self.assertEqual(profiles["test_trader"]["handle"], "test_trader")

    def test_load_profiles_corrupt_json(self):
        corrupt_file = os.path.join(self.test_prof_dir, "corrupt.json")
        with open(corrupt_file, "w") as f:
            f.write("invalid json {")
        
        try:
            profiles = load_profiles(self.test_prof_dir)
            self.assertIn("test_trader", profiles)
            self.assertNotIn("corrupt", profiles)
        finally:
            if os.path.exists(corrupt_file):
                os.remove(corrupt_file)

    def test_load_ic_weights(self):
        ic_df = load_ic_weights(self.test_ic_path)
        self.assertIn("test_trader", ic_df.index)
        self.assertEqual(ic_df.loc["test_trader", "ic_30d"], 0.1)

if __name__ == '__main__':
    unittest.main()
