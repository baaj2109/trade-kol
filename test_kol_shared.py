import unittest
import pandas as pd
import numpy as np
from kol_shared import calculate_kol_features, get_factor_scores

class TestKOLShared(unittest.TestCase):
    def setUp(self):
        # Create a sample dataframe with enough data for indicators
        # MA200 needs at least 200 rows
        dates = pd.date_range(start='2023-01-01', periods=250, freq='D')
        self.df = pd.DataFrame({
            'open': np.linspace(100, 200, 250),
            'high': np.linspace(105, 205, 250),
            'low': np.linspace(95, 195, 250),
            'close': np.linspace(100, 200, 250),
            'volume': [1000] * 250
        }, index=dates)

    def test_calculate_kol_features(self):
        df = calculate_kol_features(self.df.copy())
        self.assertIn('ma50', df.columns)
        self.assertIn('ma200', df.columns)
        self.assertIn('rsi14', df.columns)
        self.assertIn('adx14', df.columns)
        self.assertIn('bb_width', df.columns)
        self.assertIn('bb_width_20pctile', df.columns)
        self.assertIn('atr', df.columns)
        
        # Check if values are calculated (not all NaN)
        self.assertFalse(df['ma50'].dropna().empty)
        self.assertFalse(df['ma200'].dropna().empty)
        self.assertFalse(df['rsi14'].dropna().empty)

    def test_get_factor_scores_trending_up(self):
        df = calculate_kol_features(self.df.copy())
        # Force a trending up state at the last row
        last_idx = df.index[-1]
        df.loc[last_idx, 'close'] = 1000
        df.loc[last_idx, 'ma200'] = 500
        df.loc[last_idx, 'ma50'] = 600
        df.loc[last_idx, 'adx14'] = 30
        
        scores = get_factor_scores(df)
        self.assertEqual(scores['cap_044_regime_trending_up'], 1.0)
        self.assertEqual(scores['cap_045_regime_trending_down'], 0.0)

    def test_get_factor_scores_trending_down(self):
        df = calculate_kol_features(self.df.copy())
        # Force a trending down state at the last row
        last_idx = df.index[-1]
        df.loc[last_idx, 'close'] = 100
        df.loc[last_idx, 'ma200'] = 500
        df.loc[last_idx, 'ma50'] = 400
        df.loc[last_idx, 'adx14'] = 30
        
        scores = get_factor_scores(df)
        self.assertEqual(scores['cap_044_regime_trending_up'], 0.0)
        self.assertEqual(scores['cap_045_regime_trending_down'], -1.0)

    def test_get_factor_scores_bb_squeeze(self):
        df = calculate_kol_features(self.df.copy())
        last_idx = df.index[-1]
        prev_idx = df.index[-2]
        
        # Force a squeeze on prev row
        df.loc[prev_idx, 'bb_width'] = 0.01
        df.loc[prev_idx, 'bb_width_20pctile'] = 0.05
        
        # Force a breakout up on last row
        df.loc[last_idx, 'close'] = 200
        df.loc[last_idx, 'bb_upper'] = 150
        
        scores = get_factor_scores(df)
        self.assertEqual(scores['cap_021_bb_squeeze_breakout'], 1.0)

    def test_get_factor_scores_nan_handling(self):
        df = calculate_kol_features(self.df.copy())
        last_idx = df.index[-1]
        
        # Set all relevant indicators to NaN in the last row
        df.loc[last_idx, ['ma200', 'ma50', 'adx14', 'bb_upper', 'bb_lower']] = np.nan
        
        scores = get_factor_scores(df)
        self.assertEqual(scores['cap_044_regime_trending_up'], 0.0)
        self.assertEqual(scores['cap_045_regime_trending_down'], 0.0)
        self.assertEqual(scores['cap_021_bb_squeeze_breakout'], 0.0)

if __name__ == '__main__':
    unittest.main()
