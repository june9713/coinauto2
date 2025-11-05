"""
OHLCV Data Collector
Collects Open, High, Low, Close, Volume data from cryptocurrency exchanges
"""

import ccxt
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import time


class OHLCVCollector:
    """Collects OHLCV data from cryptocurrency exchanges"""

    def __init__(self, exchange_name: str = 'binance', config: Optional[Dict] = None):
        """
        Initialize OHLCV collector

        Args:
            exchange_name: Name of the exchange (binance, coinbase, etc.)
            config: Exchange configuration (API keys, etc.)
        """
        self.exchange_name = exchange_name
        self.config = config or {}

        # Initialize exchange
        exchange_class = getattr(ccxt, exchange_name)
        self.exchange = exchange_class({
            'enableRateLimit': True,
            **self.config
        })

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1h',
        since: Optional[datetime] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a symbol

        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            timeframe: Candle timeframe (1m, 5m, 15m, 1h, 4h, 1d)
            since: Start date for historical data
            limit: Maximum number of candles to fetch

        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Convert datetime to timestamp if provided
            since_ts = int(since.timestamp() * 1000) if since else None

            # Fetch data
            ohlcv = self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since_ts,
                limit=limit
            )

            # Convert to DataFrame
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )

            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)

            return df

        except Exception as e:
            print(f"Error fetching OHLCV data: {e}")
            return pd.DataFrame()

    def fetch_multiple_timeframes(
        self,
        symbol: str,
        timeframes: List[str],
        since: Optional[datetime] = None,
        limit: int = 1000
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for multiple timeframes

        Args:
            symbol: Trading pair
            timeframes: List of timeframes to fetch
            since: Start date
            limit: Maximum number of candles per timeframe

        Returns:
            Dictionary mapping timeframe to DataFrame
        """
        data = {}
        for tf in timeframes:
            print(f"Fetching {symbol} {tf} data...")
            df = self.fetch_ohlcv(symbol, tf, since, limit)
            if not df.empty:
                data[tf] = df
            time.sleep(self.exchange.rateLimit / 1000)  # Respect rate limits

        return data

    def fetch_historical_range(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data for a date range

        Args:
            symbol: Trading pair
            timeframe: Candle timeframe
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with historical OHLCV data
        """
        all_data = []
        current_date = start_date

        # Calculate the timedelta for the timeframe
        timeframe_ms = self.exchange.parse_timeframe(timeframe) * 1000
        limit = 1000

        while current_date < end_date:
            since_ts = int(current_date.timestamp() * 1000)

            try:
                ohlcv = self.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=since_ts,
                    limit=limit
                )

                if not ohlcv:
                    break

                all_data.extend(ohlcv)

                # Update current_date to the last timestamp
                last_ts = ohlcv[-1][0]
                current_date = datetime.fromtimestamp(last_ts / 1000)

                time.sleep(self.exchange.rateLimit / 1000)

            except Exception as e:
                print(f"Error fetching data: {e}")
                break

        if not all_data:
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame(
            all_data,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )

        # Remove duplicates
        df = df.drop_duplicates(subset=['timestamp'])

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)

        # Filter to requested date range
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        return df

    def get_latest_candle(self, symbol: str, timeframe: str = '1m') -> Dict:
        """
        Get the latest candle for a symbol

        Args:
            symbol: Trading pair
            timeframe: Candle timeframe

        Returns:
            Dictionary with latest candle data
        """
        df = self.fetch_ohlcv(symbol, timeframe, limit=1)
        if df.empty:
            return {}

        return df.iloc[-1].to_dict()

    def get_current_price(self, symbol: str) -> float:
        """
        Get current price for a symbol

        Args:
            symbol: Trading pair

        Returns:
            Current price
        """
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return ticker['last']
        except Exception as e:
            print(f"Error fetching current price: {e}")
            return 0.0


if __name__ == "__main__":
    # Example usage
    collector = OHLCVCollector('binance')

    # Fetch recent data
    df = collector.fetch_ohlcv('BTC/USDT', '1h', limit=100)
    print("Recent BTC/USDT data:")
    print(df.tail())

    # Fetch multiple timeframes
    data = collector.fetch_multiple_timeframes(
        'BTC/USDT',
        ['1m', '5m', '15m', '1h'],
        limit=50
    )
    print(f"\nFetched {len(data)} timeframes")

    # Get current price
    price = collector.get_current_price('BTC/USDT')
    print(f"\nCurrent BTC/USDT price: ${price:,.2f}")
