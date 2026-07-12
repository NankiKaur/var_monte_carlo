import unittest
import numpy as np
import pandas as pd
from src.returns import calculate_returns, calculate_volatility

class TestVaRModel(unittest.TestCase):
    def setUp(self):
        # Create a sample price series
        # Prices increase by exactly 1% per day for asset A, and decrease by 1% for asset B
        self.prices = pd.DataFrame({
            'Asset_A': [100.0, 101.0, 102.01],
            'Asset_B': [100.0, 99.0, 98.01]
        }, index=pd.date_range(start='2023-01-01', periods=3))
        
    def test_calculate_returns(self):
        returns = calculate_returns(self.prices)
        self.assertEqual(returns.shape, (2, 2))
        # Log return of 101/100 should be log(1.01)
        np.testing.assert_almost_equal(returns.loc['2023-01-02', 'Asset_A'], np.log(1.01))
        np.testing.assert_almost_equal(returns.loc['2023-01-03', 'Asset_A'], np.log(1.01))
        # Log return of 99/100 should be log(0.99)
        np.testing.assert_almost_equal(returns.loc['2023-01-02', 'Asset_B'], np.log(0.99))
        np.testing.assert_almost_equal(returns.loc['2023-01-03', 'Asset_B'], np.log(0.99))
        
    def test_calculate_volatility_zero(self):
        # Constant returns means standard deviation is 0
        returns = pd.DataFrame({
            'Asset_A': [0.01, 0.01, 0.01]
        }, index=pd.date_range(start='2023-01-01', periods=3))
        daily_vol, ann_vol = calculate_volatility(returns)
        self.assertEqual(daily_vol.iloc[0], 0.0)
        self.assertEqual(ann_vol.iloc[0], 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            calculate_returns([100, 101, 102])
        with self.assertRaises(ValueError):
            calculate_returns(pd.DataFrame())

if __name__ == '__main__':
    unittest.main()
