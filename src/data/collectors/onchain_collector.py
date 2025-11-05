"""
On-chain Data Collector
Collects blockchain metrics like active addresses, exchange flows, etc.
"""

import requests
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime, timedelta


class OnchainCollector:
    """Collects on-chain metrics from blockchain data providers"""

    def __init__(self, glassnode_api_key: Optional[str] = None):
        """
        Initialize on-chain collector

        Args:
            glassnode_api_key: Glassnode API key for accessing on-chain data
        """
        self.glassnode_api_key = glassnode_api_key
        self.base_url = "https://api.glassnode.com/v1/metrics"

    def fetch_glassnode_metric(
        self,
        metric: str,
        asset: str = 'BTC',
        since: Optional[datetime] = None,
        until: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Fetch metric from Glassnode API

        Args:
            metric: Metric name (e.g., 'addresses/active_count')
            asset: Asset symbol (BTC, ETH, etc.)
            since: Start date
            until: End date

        Returns:
            DataFrame with metric data
        """
        if not self.glassnode_api_key:
            print("Warning: Glassnode API key not provided")
            return pd.DataFrame()

        # Default date range
        if not since:
            since = datetime.now() - timedelta(days=365)
        if not until:
            until = datetime.now()

        # Convert to timestamps
        since_ts = int(since.timestamp())
        until_ts = int(until.timestamp())

        # Build URL
        url = f"{self.base_url}/{metric}"
        params = {
            'a': asset,
            's': since_ts,
            'u': until_ts,
            'api_key': self.glassnode_api_key
        }

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()

            data = response.json()
            df = pd.DataFrame(data)

            if 't' in df.columns and 'v' in df.columns:
                df['timestamp'] = pd.to_datetime(df['t'], unit='s')
                df['value'] = df['v']
                df = df[['timestamp', 'value']]
                df.set_index('timestamp', inplace=True)

            return df

        except Exception as e:
            print(f"Error fetching Glassnode metric {metric}: {e}")
            return pd.DataFrame()

    def get_active_addresses(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Get daily active addresses"""
        return self.fetch_glassnode_metric(
            'addresses/active_count',
            asset=asset,
            since=since
        )

    def get_exchange_netflow(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get net flow to/from exchanges
        Positive = inflow (potentially bearish)
        Negative = outflow (potentially bullish)
        """
        return self.fetch_glassnode_metric(
            'transactions/transfers_volume_exchanges_net',
            asset=asset,
            since=since
        )

    def get_nvt_ratio(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get Network Value to Transactions (NVT) ratio
        High NVT = overvalued, Low NVT = undervalued
        """
        return self.fetch_glassnode_metric(
            'indicators/nvt',
            asset=asset,
            since=since
        )

    def get_mvrv_ratio(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get Market Value to Realized Value (MVRV) ratio
        >3.5 = overheated, <1 = undervalued
        """
        return self.fetch_glassnode_metric(
            'market/mvrv',
            asset=asset,
            since=since
        )

    def get_supply_in_profit(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Get percentage of supply in profit"""
        return self.fetch_glassnode_metric(
            'supply/profit_relative',
            asset=asset,
            since=since
        )

    def get_sopr(
        self,
        asset: str = 'BTC',
        since: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get Spent Output Profit Ratio (SOPR)
        >1 = coins moving at profit, <1 = coins moving at loss
        """
        return self.fetch_glassnode_metric(
            'indicators/sopr',
            asset=asset,
            since=since
        )

    def get_fear_greed_index(self) -> Dict:
        """
        Get crypto Fear & Greed Index from alternative.me
        0-25: Extreme Fear, 25-45: Fear, 45-55: Neutral,
        55-75: Greed, 75-100: Extreme Greed
        """
        url = "https://api.alternative.me/fng/"

        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            if 'data' in data and len(data['data']) > 0:
                latest = data['data'][0]
                return {
                    'value': int(latest['value']),
                    'classification': latest['value_classification'],
                    'timestamp': datetime.fromtimestamp(int(latest['timestamp']))
                }

        except Exception as e:
            print(f"Error fetching Fear & Greed Index: {e}")

        return {}

    def extract_onchain_features(
        self,
        asset: str = 'BTC',
        lookback_days: int = 30
    ) -> Dict:
        """
        Extract all on-chain features for recent period

        Args:
            asset: Asset symbol
            lookback_days: Number of days to look back

        Returns:
            Dictionary of on-chain features
        """
        since = datetime.now() - timedelta(days=lookback_days)

        features = {
            'timestamp': datetime.now(),
            'asset': asset,
        }

        # Fetch metrics
        metrics = {
            'active_addresses': self.get_active_addresses(asset, since),
            'exchange_netflow': self.get_exchange_netflow(asset, since),
            'nvt_ratio': self.get_nvt_ratio(asset, since),
            'mvrv_ratio': self.get_mvrv_ratio(asset, since),
            'supply_in_profit': self.get_supply_in_profit(asset, since),
            'sopr': self.get_sopr(asset, since),
        }

        # Get latest values
        for name, df in metrics.items():
            if not df.empty:
                features[f'{name}_latest'] = df['value'].iloc[-1]
                features[f'{name}_mean'] = df['value'].mean()
                features[f'{name}_std'] = df['value'].std()

        # Fear & Greed Index
        fng = self.get_fear_greed_index()
        if fng:
            features['fear_greed_index'] = fng['value']
            features['fear_greed_classification'] = fng['classification']

        return features

    def get_simple_onchain_proxies(self, asset: str = 'BTC') -> Dict:
        """
        Get simple on-chain proxies without requiring API keys
        (for demonstration purposes)
        """
        # This is a placeholder for when API keys are not available
        # In production, you would fetch real data

        fear_greed = self.get_fear_greed_index()

        features = {
            'timestamp': datetime.now(),
            'asset': asset,
        }

        if fear_greed:
            features.update(fear_greed)

        return features


if __name__ == "__main__":
    # Example usage (requires Glassnode API key for full functionality)
    collector = OnchainCollector()

    # Get Fear & Greed Index (free, no API key required)
    fng = collector.get_fear_greed_index()
    print("Fear & Greed Index:")
    print(f"Value: {fng.get('value')}")
    print(f"Classification: {fng.get('classification')}")
    print(f"Timestamp: {fng.get('timestamp')}")

    # Get simple proxies
    print("\nSimple On-chain Proxies:")
    proxies = collector.get_simple_onchain_proxies('BTC')
    for key, value in proxies.items():
        print(f"{key}: {value}")

    # Note: For full functionality, set GLASSNODE_API_KEY environment variable
    # collector = OnchainCollector(glassnode_api_key='your_api_key')
    # features = collector.extract_onchain_features('BTC')
