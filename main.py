"""
HATS (Hierarchical Adaptive Trading System) - Main Entry Point
Advanced AI-based cryptocurrency trading system
"""

import sys
import yaml
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Add path
sys.path.append(str(Path(__file__).parent))

from src.data.collectors.ohlcv_collector import OHLCVCollector
from src.data.collectors.orderbook_collector import OrderBookCollector
from src.data.collectors.onchain_collector import OnchainCollector
from src.data.collectors.sentiment_collector import SentimentCollector
from src.data.preprocessors.feature_engineer import FeatureEngineer
from src.models.neural_networks.hybrid_model import HybridModel
from src.models.reinforcement.hrl_agent import HRLAgent
from src.risk.position_sizer import PositionSizer


def load_config(config_path: str = 'config/config.yaml'):
    """Load configuration file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def collect_data(config: dict, symbol: str, timeframe: str, limit: int = 1000):
    """
    Collect various market data

    Args:
        config: Configuration dictionary
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Timeframe (e.g., '1h')
        limit: Number of candles

    Returns:
        Dictionary containing various data
    """
    print(f"\n{'='*60}")
    print(f"Data Collection Started: {symbol} {timeframe}")
    print(f"{'='*60}\n")

    # OHLCV data
    print("1. Collecting OHLCV data...")
    ohlcv_collector = OHLCVCollector(
        exchange_name=config['exchange']['name']
    )
    ohlcv_data = ohlcv_collector.fetch_ohlcv(symbol, timeframe, limit=limit)
    print(f"    {len(ohlcv_data)} candles collected")

    # Orderbook data
    print("\n2. Collecting orderbook data...")
    orderbook_collector = OrderBookCollector(
        exchange_name=config['exchange']['name']
    )
    orderbook_features = orderbook_collector.extract_features(symbol)
    print(f"    Orderbook features extracted")

    # Onchain data (requires API key)
    print("\n3. Collecting onchain data...")
    onchain_collector = OnchainCollector()
    onchain_features = onchain_collector.get_simple_onchain_proxies(
        symbol.split('/')[0]
    )
    print(f"    Onchain features extracted")

    # Sentiment data
    print("\n4. Collecting sentiment data...")
    sentiment_collector = SentimentCollector()
    sentiment_features = sentiment_collector.extract_sentiment_features(
        symbol.split('/')[0]
    )
    print(f"    Sentiment features extracted")

    return {
        'ohlcv': ohlcv_data,
        'orderbook': orderbook_features,
        'onchain': onchain_features,
        'sentiment': sentiment_features
    }


def engineer_features(data: dict, config: dict):
    """
    Feature engineering

    Args:
        data: Raw data dictionary
        config: Configuration

    Returns:
        DataFrame with engineered features
    """
    print(f"\n{'='*60}")
    print("Feature Engineering Started")
    print(f"{'='*60}\n")

    engineer = FeatureEngineer(config.get('features'))

    # Add technical indicators
    print("1. Adding technical indicators...")
    df = engineer.add_technical_indicators(data['ohlcv'])
    print(f"    {len(df.columns)} features created")

    # Add price/volume features
    print("\n2. Adding price/volume features...")
    df = engineer.add_price_features(df)
    df = engineer.add_volume_features(df)
    print(f"    {len(df.columns)} features (total)")

    # Add time features
    print("\n3. Adding time features...")
    df = engineer.add_time_features(df)
    print(f"    {len(df.columns)} features (total)")

    # Remove NaN values
    df = df.dropna()
    print(f"\nFinal feature matrix shape: {df.shape}")

    return df


def create_model(config: dict, input_size: int, sequence_length: int):
    """
    Create hybrid neural network model

    Args:
        config: Configuration
        input_size: Number of input features
        sequence_length: Sequence length

    Returns:
        Model instance
    """
    print(f"\n{'='*60}")
    print("Creating Hybrid Neural Network Model")
    print(f"{'='*60}\n")

    model_config = config['models']['hybrid_nn']

    model = HybridModel(
        input_size=input_size,
        sequence_length=sequence_length,
        output_size=1,
        cnn_channels=model_config['components']['cnn']['filters'],
        lstm_hidden=model_config['components']['lstm']['units'][0],
        lstm_layers=len(model_config['components']['lstm']['units']),
        transformer_heads=model_config['components']['transformer']['heads'],
        transformer_layers=model_config['components']['transformer']['depth'],
        transformer_dim=model_config['components']['transformer']['ff_dim'] // 4,
        dropout=model_config['components']['lstm']['dropout']
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model Configuration:")
    print(f"  - Input Size: {input_size}")
    print(f"  - Sequence Length: {sequence_length}")
    print(f"  - CNN Channels: {model_config['components']['cnn']['filters']}")
    print(f"  - LSTM Hidden: {model_config['components']['lstm']['units']}")
    print(f"  - Transformer Heads: {model_config['components']['transformer']['heads']}")
    print(f"\nParameters:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")

    return model


def create_hrl_agent(config: dict):
    """
    Create HRL agent

    Args:
        config: Configuration

    Returns:
        HRL agent instance
    """
    print(f"\n{'='*60}")
    print("Creating HRL Agent")
    print(f"{'='*60}\n")

    hrl_config = config['models']['hrl']

    agent = HRLAgent(
        meta_state_dim=20,
        meta_action_dim=6,
        exec_state_dim=50,
        exec_action_dim=2,
        config=hrl_config
    )

    print("HRL Agent Configuration:")
    print(f"  - Meta Policy: {hrl_config['meta_policy']['algorithm'].upper()}")
    print(f"    * Update Interval: {hrl_config['meta_policy']['update_interval']} steps")
    print(f"    * Learning Rate: {hrl_config['meta_policy']['learning_rate']}")
    print(f"\n  - Execution Policy: {hrl_config['execution_policy']['algorithm'].upper()}")
    print(f"    * Update Interval: {hrl_config['execution_policy']['update_interval']} steps")
    print(f"    * Learning Rate: {hrl_config['execution_policy']['learning_rate']}")

    return agent


def analyze_market(df: pd.DataFrame):
    """
    Analyze current market conditions

    Args:
        df: Feature DataFrame

    Returns:
        Market analysis dictionary
    """
    latest = df.iloc[-1]

    analysis = {
        'price': latest['close'],
        'volume': latest['volume'],
        'rsi_14': latest.get('rsi_14', None),
        'macd': latest.get('macd_12_26', None),
        'trend': 'bullish' if latest.get('ema_21', 0) > latest.get('ema_55', 0) else 'bearish',
        'volatility': df['close'].pct_change().std() * 100,
    }

    return analysis


def demonstrate_system(config: dict, symbol: str = 'BTC/USDT', timeframe: str = '1h'):
    """
    Demonstrate system capabilities

    Args:
        config: Configuration
        symbol: Trading pair
        timeframe: Timeframe
    """
    print(f"\n{'#'*60}")
    print(f"# HATS - Hierarchical Adaptive Trading System")
    print(f"# Advanced AI Trading System Demo")
    print(f"{'#'*60}")

    # 1. Collect data
    data = collect_data(config, symbol, timeframe, limit=500)

    # 2. Feature engineering
    df = engineer_features(data, config)

    # 3. Market analysis
    print(f"\n{'='*60}")
    print("Market Analysis")
    print(f"{'='*60}\n")

    analysis = analyze_market(df)
    print(f"Current Price: ${analysis['price']:,.2f}")
    print(f"Volume: {analysis['volume']:,.2f}")
    if analysis['rsi_14']:
        print(f"RSI(14): {analysis['rsi_14']:.2f}")
    if analysis['macd']:
        print(f"MACD: {analysis['macd']:.4f}")
    print(f"Trend: {analysis['trend'].upper()}")
    print(f"Volatility: {analysis['volatility']:.2f}%")

    # 4. Create hybrid model
    model = create_model(
        config,
        input_size=len(df.columns),
        sequence_length=100
    )

    # 5. Create HRL agent
    agent = create_hrl_agent(config)

    # 6. Position sizing example
    print(f"\n{'='*60}")
    print("Risk Management & Position Sizing")
    print(f"{'='*60}\n")

    position_sizer = PositionSizer(config['risk']['position_sizing'])

    capital = 10000
    entry_price = analysis['price']
    stop_loss = entry_price * 0.97  # 3% stop loss

    position_size = position_sizer.calculate_position_size(
        capital=capital,
        entry_price=entry_price,
        stop_loss_price=stop_loss,
        win_rate=0.60,
        avg_win=2000,
        avg_loss=1000
    )

    position_value = position_size * entry_price

    print(f"Capital: ${capital:,.2f}")
    print(f"Entry Price: ${entry_price:,.2f}")
    print(f"Stop Loss: ${stop_loss:,.2f} (-3.00%)")
    print(f"\nPosition Calculation:")
    print(f"  - Size: {position_size:.6f} {symbol.split('/')[0]}")
    print(f"  - Value: ${position_value:,.2f}")
    print(f"  - Exposure: {position_value/capital:.1%} of capital")
    print(f"  - Risk per unit: ${entry_price - stop_loss:.2f} per unit")
    print(f"  - Total risk: ${position_size * (entry_price - stop_loss):.2f}")

    # 7. Summary
    print(f"\n{'='*60}")
    print("System Summary")
    print(f"{'='*60}\n")

    print("Data Collection Status:")
    print(f"  - OHLCV: {len(data['ohlcv'])} candles")
    print(f"  - Orderbook: {len(data['orderbook'])} features")
    print(f"  - Onchain: {len(data['onchain'])} features")
    print(f"  - Sentiment: {len(data['sentiment'])} features")

    print(f"\nFeature Engineering Status:")
    print(f"  - {len(df.columns)} total features")
    print(f"  - {len(df)} data points")

    print(f"\nModel Components Status:")
    print(f"  - Hybrid Neural Network: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"  - HRL Agent: 2 levels (Meta + Execution)")

    print(f"\nRisk Management Configuration:")
    print(f"  - Position Sizing: Kelly Criterion (0.25x)")
    print(f"  - Max Drawdown: {config['risk']['limits']['max_drawdown']:.1%}")
    print(f"  - Max Daily Loss: {config['risk']['limits']['max_daily_loss']:.2%}")

    print(f"\n{'#'*60}")
    print("# Demo Completed!")
    print("# For live trading, please conduct thorough backtesting first.")
    print(f"{'#'*60}\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='HATS - Hierarchical Adaptive Trading System'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Configuration file path'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        default='BTC/USDT',
        help='Trading pair (e.g., BTC/USDT)'
    )
    parser.add_argument(
        '--timeframe',
        type=str,
        default='1h',
        help='Timeframe (e.g., 1h, 4h, 1d)'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['demo', 'backtest', 'paper', 'live'],
        default='demo',
        help='Operation mode'
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Execute based on mode
    if args.mode == 'demo':
        demonstrate_system(config, args.symbol, args.timeframe)
    elif args.mode == 'backtest':
        print("Backtesting mode coming soon...")
    elif args.mode == 'paper':
        print("Paper trading mode coming soon...")
    elif args.mode == 'live':
        print("Live trading mode coming soon...")
        print("WARNING: Live trading involves real money - backtest thoroughly first!")


if __name__ == "__main__":
    main()
