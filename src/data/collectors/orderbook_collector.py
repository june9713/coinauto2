"""
Order Book Data Collector
Collects order book (depth) data for analyzing market microstructure
"""

import ccxt
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime


class OrderBookCollector:
    """Collects and processes order book data"""

    def __init__(self, exchange_name: str = 'binance', config: Optional[Dict] = None):
        """
        Initialize order book collector

        Args:
            exchange_name: Name of the exchange
            config: Exchange configuration
        """
        self.exchange_name = exchange_name
        self.config = config or {}

        # Initialize exchange
        exchange_class = getattr(ccxt, exchange_name)
        self.exchange = exchange_class({
            'enableRateLimit': True,
            **self.config
        })

    def fetch_order_book(
        self,
        symbol: str,
        limit: int = 20
    ) -> Dict:
        """
        Fetch current order book

        Args:
            symbol: Trading pair
            limit: Number of price levels to fetch

        Returns:
            Order book data with bids and asks
        """
        try:
            orderbook = self.exchange.fetch_order_book(symbol, limit=limit)
            return orderbook
        except Exception as e:
            print(f"Error fetching order book: {e}")
            return {'bids': [], 'asks': []}

    def calculate_bid_ask_spread(self, orderbook: Dict) -> float:
        """
        Calculate bid-ask spread

        Args:
            orderbook: Order book data

        Returns:
            Spread as a percentage
        """
        if not orderbook['bids'] or not orderbook['asks']:
            return 0.0

        best_bid = orderbook['bids'][0][0]
        best_ask = orderbook['asks'][0][0]

        spread = (best_ask - best_bid) / best_bid * 100
        return spread

    def calculate_imbalance(self, orderbook: Dict, levels: int = 5) -> float:
        """
        Calculate order book imbalance
        Positive values indicate buying pressure, negative indicate selling pressure

        Args:
            orderbook: Order book data
            levels: Number of levels to consider

        Returns:
            Imbalance ratio [-1, 1]
        """
        if not orderbook['bids'] or not orderbook['asks']:
            return 0.0

        # Sum volumes for top N levels
        bid_volume = sum([bid[1] for bid in orderbook['bids'][:levels]])
        ask_volume = sum([ask[1] for ask in orderbook['asks'][:levels]])

        if bid_volume + ask_volume == 0:
            return 0.0

        # Calculate imbalance
        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        return imbalance

    def calculate_microprice(self, orderbook: Dict) -> float:
        """
        Calculate microprice (volume-weighted mid-price)

        Args:
            orderbook: Order book data

        Returns:
            Microprice
        """
        if not orderbook['bids'] or not orderbook['asks']:
            return 0.0

        best_bid_price = orderbook['bids'][0][0]
        best_bid_volume = orderbook['bids'][0][1]
        best_ask_price = orderbook['asks'][0][0]
        best_ask_volume = orderbook['asks'][0][1]

        if best_bid_volume + best_ask_volume == 0:
            return (best_bid_price + best_ask_price) / 2

        microprice = (
            best_bid_price * best_ask_volume + best_ask_price * best_bid_volume
        ) / (best_bid_volume + best_ask_volume)

        return microprice

    def calculate_depth(
        self,
        orderbook: Dict,
        price_range_percent: float = 1.0
    ) -> Tuple[float, float]:
        """
        Calculate order book depth within a price range

        Args:
            orderbook: Order book data
            price_range_percent: Price range to consider (%)

        Returns:
            Tuple of (bid_depth, ask_depth)
        """
        if not orderbook['bids'] or not orderbook['asks']:
            return 0.0, 0.0

        best_bid = orderbook['bids'][0][0]
        best_ask = orderbook['asks'][0][0]

        # Calculate price thresholds
        bid_threshold = best_bid * (1 - price_range_percent / 100)
        ask_threshold = best_ask * (1 + price_range_percent / 100)

        # Sum volumes within range
        bid_depth = sum([
            bid[1] for bid in orderbook['bids']
            if bid[0] >= bid_threshold
        ])

        ask_depth = sum([
            ask[1] for ask in orderbook['asks']
            if ask[0] <= ask_threshold
        ])

        return bid_depth, ask_depth

    def extract_features(self, symbol: str, limit: int = 20) -> Dict:
        """
        Extract all order book features

        Args:
            symbol: Trading pair
            limit: Number of order book levels

        Returns:
            Dictionary of order book features
        """
        orderbook = self.fetch_order_book(symbol, limit)

        if not orderbook['bids'] or not orderbook['asks']:
            return {}

        # Calculate features
        spread = self.calculate_bid_ask_spread(orderbook)
        imbalance_5 = self.calculate_imbalance(orderbook, levels=5)
        imbalance_10 = self.calculate_imbalance(orderbook, levels=10)
        microprice = self.calculate_microprice(orderbook)
        bid_depth, ask_depth = self.calculate_depth(orderbook, price_range_percent=1.0)

        # Best bid/ask
        best_bid = orderbook['bids'][0][0]
        best_ask = orderbook['asks'][0][0]
        mid_price = (best_bid + best_ask) / 2

        # Volume at best levels
        best_bid_volume = orderbook['bids'][0][1]
        best_ask_volume = orderbook['asks'][0][1]

        features = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'mid_price': mid_price,
            'spread_percent': spread,
            'best_bid_volume': best_bid_volume,
            'best_ask_volume': best_ask_volume,
            'imbalance_5': imbalance_5,
            'imbalance_10': imbalance_10,
            'microprice': microprice,
            'bid_depth_1pct': bid_depth,
            'ask_depth_1pct': ask_depth,
            'depth_ratio': bid_depth / ask_depth if ask_depth > 0 else 0.0,
        }

        return features

    def to_dataframe(self, features: Dict) -> pd.DataFrame:
        """
        Convert features to DataFrame

        Args:
            features: Order book features

        Returns:
            DataFrame with features
        """
        return pd.DataFrame([features])


if __name__ == "__main__":
    # Example usage
    collector = OrderBookCollector('binance')

    # Fetch order book
    orderbook = collector.fetch_order_book('BTC/USDT', limit=20)
    print(f"Bids: {len(orderbook['bids'])}, Asks: {len(orderbook['asks'])}")

    # Calculate metrics
    spread = collector.calculate_bid_ask_spread(orderbook)
    imbalance = collector.calculate_imbalance(orderbook)
    microprice = collector.calculate_microprice(orderbook)

    print(f"\nSpread: {spread:.4f}%")
    print(f"Imbalance: {imbalance:.4f}")
    print(f"Microprice: ${microprice:,.2f}")

    # Extract all features
    features = collector.extract_features('BTC/USDT')
    print("\nOrder Book Features:")
    for key, value in features.items():
        if key != 'timestamp':
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
