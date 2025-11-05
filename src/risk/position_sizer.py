"""
Position Sizing Module
Implements various position sizing strategies including Kelly Criterion
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from scipy.optimize import minimize


class PositionSizer:
    """Position sizing calculator for crypto trading"""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize position sizer

        Args:
            config: Configuration dictionary with risk parameters
        """
        self.config = config or {}
        self.method = self.config.get('method', 'kelly')
        self.max_position_size = self.config.get('max_position_size', 0.10)
        self.kelly_fraction = self.config.get('kelly_fraction', 0.25)

    def calculate_position_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None,
        volatility: Optional[float] = None
    ) -> float:
        """
        Calculate position size based on configured method

        Args:
            capital: Total capital
            entry_price: Entry price
            stop_loss_price: Stop loss price
            win_rate: Historical win rate (for Kelly)
            avg_win: Average win amount (for Kelly)
            avg_loss: Average loss amount (for Kelly)
            volatility: Current volatility (for volatility-based)

        Returns:
            Position size in base currency
        """
        if self.method == 'fixed':
            size = self._fixed_risk(capital, entry_price, stop_loss_price)

        elif self.method == 'volatility':
            size = self._volatility_based(capital, entry_price, volatility)

        elif self.method == 'kelly':
            size = self._kelly_criterion(
                capital, entry_price, stop_loss_price,
                win_rate, avg_win, avg_loss
            )

        elif self.method == 'risk_parity':
            size = self._risk_parity(capital, volatility)

        else:
            raise ValueError(f"Unknown position sizing method: {self.method}")

        # Apply maximum position size limit
        max_size = capital * self.max_position_size / entry_price
        size = min(size, max_size)

        return size

    def _fixed_risk(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        risk_percent: float = 0.02
    ) -> float:
        """
        Fixed risk per trade (e.g., 1-2% of capital)

        Args:
            capital: Total capital
            entry_price: Entry price
            stop_loss_price: Stop loss price
            risk_percent: Risk per trade (default 2%)

        Returns:
            Position size
        """
        risk_amount = capital * risk_percent
        risk_per_unit = abs(entry_price - stop_loss_price)

        if risk_per_unit == 0:
            return 0.0

        position_size = risk_amount / risk_per_unit
        return position_size

    def _volatility_based(
        self,
        capital: float,
        entry_price: float,
        volatility: float,
        target_volatility: float = 0.15
    ) -> float:
        """
        Volatility-adjusted position sizing

        Args:
            capital: Total capital
            entry_price: Entry price
            volatility: Current volatility (ATR or std)
            target_volatility: Target portfolio volatility

        Returns:
            Position size
        """
        if volatility == 0:
            return 0.0

        # Scale position inversely with volatility
        vol_scalar = target_volatility / volatility
        base_size = capital * 0.1 / entry_price  # 10% base allocation

        position_size = base_size * min(vol_scalar, 2.0)  # Cap at 2x
        return position_size

    def _kelly_criterion(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None
    ) -> float:
        """
        Kelly Criterion position sizing

        Formula: f* = (p * b - q) / b
        where:
        - p = win probability
        - q = loss probability (1-p)
        - b = win/loss ratio

        Args:
            capital: Total capital
            entry_price: Entry price
            stop_loss_price: Stop loss price
            win_rate: Win rate (0 to 1)
            avg_win: Average win amount
            avg_loss: Average loss amount

        Returns:
            Position size
        """
        # Use default values if not provided
        if win_rate is None:
            win_rate = 0.55  # Assume 55% win rate

        if avg_win is None or avg_loss is None:
            # Estimate from entry and stop
            risk = abs(entry_price - stop_loss_price)
            avg_loss = risk
            avg_win = risk * 2.0  # Assume 2:1 reward:risk

        if avg_loss == 0:
            return 0.0

        # Calculate Kelly percentage
        p = win_rate
        q = 1 - win_rate
        b = avg_win / avg_loss

        kelly_pct = (p * b - q) / b

        # Apply fractional Kelly (0.25 = quarter Kelly)
        kelly_pct = max(0, kelly_pct * self.kelly_fraction)

        # Convert to position size
        position_value = capital * kelly_pct
        position_size = position_value / entry_price

        return position_size

    def _risk_parity(
        self,
        capital: float,
        volatility: float,
        target_risk: float = 0.10
    ) -> float:
        """
        Risk parity position sizing

        Args:
            capital: Total capital
            volatility: Asset volatility
            target_risk: Target risk contribution

        Returns:
            Position size
        """
        if volatility == 0:
            return 0.0

        # Inverse volatility weighting
        weight = target_risk / volatility
        position_value = capital * weight
        return position_value


class PortfolioPositionSizer:
    """Position sizing across multiple assets"""

    def __init__(self, config: Optional[Dict] = None):
        """Initialize portfolio position sizer"""
        self.config = config or {}
        self.max_correlated_exposure = self.config.get('max_correlated_exposure', 0.30)

    def calculate_portfolio_positions(
        self,
        capital: float,
        signals: Dict[str, float],
        prices: Dict[str, float],
        volatilities: Dict[str, float],
        correlation_matrix: Optional[pd.DataFrame] = None
    ) -> Dict[str, float]:
        """
        Calculate position sizes for portfolio of assets

        Args:
            capital: Total capital
            signals: Dict of {symbol: signal_strength}
            prices: Dict of {symbol: current_price}
            volatilities: Dict of {symbol: volatility}
            correlation_matrix: Correlation matrix between assets

        Returns:
            Dict of {symbol: position_size}
        """
        positions = {}

        # Risk parity weights
        total_inv_vol = sum(1 / volatilities[s] for s in signals.keys() if volatilities[s] > 0)

        for symbol, signal in signals.items():
            if signal == 0 or volatilities[symbol] == 0:
                positions[symbol] = 0.0
                continue

            # Base weight from risk parity
            base_weight = (1 / volatilities[symbol]) / total_inv_vol

            # Adjust for signal strength
            adjusted_weight = base_weight * abs(signal)

            # Calculate position size
            position_value = capital * adjusted_weight
            position_size = position_value / prices[symbol]

            # Apply sign from signal
            positions[symbol] = position_size if signal > 0 else -position_size

        # Adjust for correlation if provided
        if correlation_matrix is not None:
            positions = self._adjust_for_correlation(
                positions, correlation_matrix, capital, prices
            )

        return positions

    def _adjust_for_correlation(
        self,
        positions: Dict[str, float],
        correlation_matrix: pd.DataFrame,
        capital: float,
        prices: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Adjust positions to account for correlation

        Args:
            positions: Initial positions
            correlation_matrix: Asset correlations
            capital: Total capital
            prices: Current prices

        Returns:
            Adjusted positions
        """
        # Check correlation clusters
        high_corr_threshold = 0.7

        for i, asset1 in enumerate(positions.keys()):
            for asset2 in list(positions.keys())[i+1:]:
                if asset1 in correlation_matrix.index and asset2 in correlation_matrix.columns:
                    corr = correlation_matrix.loc[asset1, asset2]

                    if abs(corr) > high_corr_threshold:
                        # Reduce positions in highly correlated assets
                        reduction_factor = 0.7

                        positions[asset1] *= reduction_factor
                        positions[asset2] *= reduction_factor

        return positions


if __name__ == "__main__":
    # Example usage
    sizer = PositionSizer({'method': 'kelly', 'kelly_fraction': 0.25})

    capital = 10000
    entry_price = 50000
    stop_loss = 48000
    win_rate = 0.60
    avg_win = 2000
    avg_loss = 1000

    position_size = sizer.calculate_position_size(
        capital=capital,
        entry_price=entry_price,
        stop_loss_price=stop_loss,
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss
    )

    position_value = position_size * entry_price

    print(f"Capital: ${capital:,.2f}")
    print(f"Entry Price: ${entry_price:,.2f}")
    print(f"Stop Loss: ${stop_loss:,.2f}")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Avg Win/Loss: ${avg_win:,.2f} / ${avg_loss:,.2f}")
    print(f"\nPosition Size: {position_size:.4f} units")
    print(f"Position Value: ${position_value:,.2f}")
    print(f"% of Capital: {position_value/capital:.1%}")
