import pandas as pd
import numpy as np
from backtesting import Strategy
from backtesting.lib import crossover

class MACrossStrategy(Strategy):
    """
    Uses the 'backtesting' library interface.
    Fast and slow MA lengths will be passed via params.
    """
    def init(self):
        fast = self.params.fast
        slow = self.params.slow
        price = self.data.Close
        self.ma_fast = self.I(pd.Series.rolling, price, fast).mean()
        self.ma_slow = self.I(pd.Series.rolling, price, slow).mean()
        # alternative: self.ma_fast = self.I(lambda s: s.rolling(fast).mean(), price)

    def next(self):
        if crossover(self.ma_fast, self.ma_slow):
            # go long with full equity
            self.position.close()
            self.buy()
        elif crossover(self.ma_slow, self.ma_fast):
            # exit / short not implemented (flat)
            self.position.close()

# Pandas-based signal generator (returns signals series)
def macross_signals(df, fast=20, slow=50):
    df = df.copy()
    df['ma_fast'] = df['Close'].rolling(fast).mean()
    df['ma_slow'] = df['Close'].rolling(slow).mean()
    # signal: 1 = long, 0 = flat
    df['signal'] = 0
    df.loc[df['ma_fast'] > df['ma_slow'], 'signal'] = 1
    df['signal'] = df['signal'].shift(1).fillna(0)  # act next bar
    return df
