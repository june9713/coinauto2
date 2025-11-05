"""
Feature Engineering Module
Calculates technical indicators and prepares features for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import pandas_ta as ta


class FeatureEngineer:
    """Generates features from raw market data"""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize feature engineer

        Args:
            config: Configuration for feature generation
        """
        self.config = config or {}

    def add_technical_indicators(
        self,
        df: pd.DataFrame,
        indicators: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Add technical indicators to dataframe

        Args:
            df: DataFrame with OHLCV data
            indicators: Dictionary of indicators to calculate

        Returns:
            DataFrame with added indicators
        """
        df = df.copy()

        if indicators is None:
            indicators = self._get_default_indicators()

        # Trend indicators
        if 'trend' in indicators:
            for indicator in indicators['trend']:
                if 'sma' in indicator:
                    for period in indicator['sma']:
                        df[f'sma_{period}'] = ta.sma(df['close'], length=period)

                if 'ema' in indicator:
                    for period in indicator['ema']:
                        df[f'ema_{period}'] = ta.ema(df['close'], length=period)

                if 'macd' in indicator:
                    for params in indicator['macd']:
                        macd = ta.macd(df['close'], fast=params[0], slow=params[1], signal=params[2])
                        if macd is not None:
                            df[f'macd_{params[0]}_{params[1]}'] = macd[f'MACD_{params[0]}_{params[1]}_{params[2]}']
                            df[f'macd_signal_{params[0]}_{params[1]}'] = macd[f'MACDs_{params[0]}_{params[1]}_{params[2]}']
                            df[f'macd_hist_{params[0]}_{params[1]}'] = macd[f'MACDh_{params[0]}_{params[1]}_{params[2]}']

                if 'adx' in indicator:
                    for period in indicator['adx']:
                        adx = ta.adx(df['high'], df['low'], df['close'], length=period)
                        if adx is not None:
                            df[f'adx_{period}'] = adx[f'ADX_{period}']

        # Momentum indicators
        if 'momentum' in indicators:
            for indicator in indicators['momentum']:
                if 'rsi' in indicator:
                    for period in indicator['rsi']:
                        df[f'rsi_{period}'] = ta.rsi(df['close'], length=period)

                if 'stoch' in indicator:
                    for params in indicator['stoch']:
                        stoch = ta.stoch(df['high'], df['low'], df['close'],
                                       k=params[0], d=params[1], smooth_k=params[2])
                        if stoch is not None:
                            df[f'stoch_k_{params[0]}'] = stoch[f'STOCHk_{params[0]}_{params[1]}_{params[2]}']
                            df[f'stoch_d_{params[0]}'] = stoch[f'STOCHd_{params[0]}_{params[1]}_{params[2]}']

                if 'roc' in indicator:
                    for period in indicator['roc']:
                        df[f'roc_{period}'] = ta.roc(df['close'], length=period)

        # Volatility indicators
        if 'volatility' in indicators:
            for indicator in indicators['volatility']:
                if 'atr' in indicator:
                    for period in indicator['atr']:
                        df[f'atr_{period}'] = ta.atr(df['high'], df['low'], df['close'], length=period)

                if 'bbands' in indicator:
                    for params in indicator['bbands']:
                        bb = ta.bbands(df['close'], length=params[0], std=params[1])
                        if bb is not None:
                            df[f'bb_upper_{params[0]}'] = bb[f'BBU_{params[0]}_{params[1]}']
                            df[f'bb_middle_{params[0]}'] = bb[f'BBM_{params[0]}_{params[1]}']
                            df[f'bb_lower_{params[0]}'] = bb[f'BBL_{params[0]}_{params[1]}']
                            df[f'bb_width_{params[0]}'] = (bb[f'BBU_{params[0]}_{params[1]}'] - bb[f'BBL_{params[0]}_{params[1]}']) / bb[f'BBM_{params[0]}_{params[1]}']

        # Volume indicators
        if 'volume' in indicators:
            for indicator in indicators['volume']:
                if 'obv' in indicator:
                    df['obv'] = ta.obv(df['close'], df['volume'])

                if 'cmf' in indicator:
                    for period in indicator['cmf']:
                        df[f'cmf_{period}'] = ta.cmf(df['high'], df['low'], df['close'], df['volume'], length=period)

        return df

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price-based features

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with price features
        """
        df = df.copy()

        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Price changes
        df['price_change'] = df['close'] - df['open']
        df['price_change_pct'] = (df['close'] - df['open']) / df['open']

        # High-Low range
        df['hl_range'] = df['high'] - df['low']
        df['hl_range_pct'] = (df['high'] - df['low']) / df['close']

        # Body and wicks (candlestick patterns)
        df['body'] = abs(df['close'] - df['open'])
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']

        # Typical price
        df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3

        return df

    def add_volume_features(self, df: pd.DataFrame, windows: List[int] = None) -> pd.DataFrame:
        """
        Add volume-based features

        Args:
            df: DataFrame with OHLCV data
            windows: Window sizes for rolling calculations

        Returns:
            DataFrame with volume features
        """
        df = df.copy()

        if windows is None:
            windows = [5, 10, 20, 55]

        # Volume changes
        df['volume_change'] = df['volume'].pct_change()

        # Rolling volume statistics
        for window in windows:
            df[f'volume_ma_{window}'] = df['volume'].rolling(window=window).mean()
            df[f'volume_std_{window}'] = df['volume'].rolling(window=window).std()
            df[f'volume_ratio_{window}'] = df['volume'] / df[f'volume_ma_{window}']

        # Volume-price relationship
        df['volume_price_trend'] = df['volume'] * df['returns']

        return df

    def add_lag_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int] = None
    ) -> pd.DataFrame:
        """
        Add lagged features

        Args:
            df: DataFrame
            columns: Columns to create lags for
            lags: Lag periods

        Returns:
            DataFrame with lagged features
        """
        df = df.copy()

        if lags is None:
            lags = [1, 2, 3, 5, 10]

        for col in columns:
            if col in df.columns:
                for lag in lags:
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)

        return df

    def add_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        windows: List[int] = None
    ) -> pd.DataFrame:
        """
        Add rolling statistics

        Args:
            df: DataFrame
            columns: Columns to calculate statistics for
            windows: Window sizes

        Returns:
            DataFrame with rolling features
        """
        df = df.copy()

        if windows is None:
            windows = [5, 10, 20, 50]

        for col in columns:
            if col in df.columns:
                for window in windows:
                    df[f'{col}_mean_{window}'] = df[col].rolling(window=window).mean()
                    df[f'{col}_std_{window}'] = df[col].rolling(window=window).std()
                    df[f'{col}_min_{window}'] = df[col].rolling(window=window).min()
                    df[f'{col}_max_{window}'] = df[col].rolling(window=window).max()

        return df

    def add_market_microstructure_features(
        self,
        df: pd.DataFrame,
        orderbook_features: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Add market microstructure features

        Args:
            df: DataFrame with OHLCV data
            orderbook_features: DataFrame with orderbook features

        Returns:
            DataFrame with microstructure features
        """
        df = df.copy()

        # If orderbook features provided, merge them
        if orderbook_features is not None and not orderbook_features.empty:
            df = df.join(orderbook_features, how='left')

        # Calculate spread proxy (high-low as % of close)
        df['spread_proxy'] = (df['high'] - df['low']) / df['close']

        # Trade intensity proxy
        df['trade_intensity'] = df['volume'] / df['hl_range'].replace(0, np.nan)

        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features

        Args:
            df: DataFrame with datetime index

        Returns:
            DataFrame with time features
        """
        df = df.copy()

        # Extract time components
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month

        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    def create_feature_matrix(
        self,
        df: pd.DataFrame,
        orderbook_features: Optional[pd.DataFrame] = None,
        onchain_features: Optional[pd.DataFrame] = None,
        sentiment_features: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Create complete feature matrix

        Args:
            df: DataFrame with OHLCV data
            orderbook_features: Orderbook features
            onchain_features: On-chain features
            sentiment_features: Sentiment features

        Returns:
            Complete feature matrix
        """
        # Add all features
        df = self.add_technical_indicators(df)
        df = self.add_price_features(df)
        df = self.add_volume_features(df)
        df = self.add_time_features(df)
        df = self.add_market_microstructure_features(df, orderbook_features)

        # Add lag features for key indicators
        lag_cols = ['returns', 'volume', 'rsi_14', 'macd_12_26']
        df = self.add_lag_features(df, lag_cols, lags=[1, 2, 3, 5])

        # Merge external features if provided
        if onchain_features is not None and not onchain_features.empty:
            df = df.join(onchain_features, how='left')

        if sentiment_features is not None and not sentiment_features.empty:
            df = df.join(sentiment_features, how='left')

        # Drop NaN rows (from indicators requiring history)
        df = df.dropna()

        return df

    def _get_default_indicators(self) -> Dict:
        """Get default indicator configuration"""
        return {
            'trend': [
                {'sma': [20, 50, 100, 200]},
                {'ema': [9, 21, 55]},
                {'macd': [[12, 26, 9]]},
                {'adx': [14]}
            ],
            'momentum': [
                {'rsi': [14, 30]},
                {'stoch': [[14, 3, 3]]},
                {'roc': [10]}
            ],
            'volatility': [
                {'atr': [14]},
                {'bbands': [[20, 2]]}
            ],
            'volume': [
                {'obv': []},
                {'cmf': [20]}
            ]
        }


if __name__ == "__main__":
    # Example usage
    from src.data.collectors.ohlcv_collector import OHLCVCollector

    # Collect data
    collector = OHLCVCollector('binance')
    df = collector.fetch_ohlcv('BTC/USDT', '1h', limit=500)

    print("Original data shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())

    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.create_feature_matrix(df)

    print(f"\nFeature matrix shape: {df_features.shape}")
    print(f"Number of features: {len(df_features.columns)}")
    print("\nFeature columns:")
    print(df_features.columns.tolist())
