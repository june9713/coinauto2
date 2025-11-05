"""
Hierarchical Reinforcement Learning Agent
Implements 2-layer HRL: Meta Policy (strategic) + Execution Policy (tactical)
"""

import gym
import numpy as np
from typing import Dict, Tuple, Optional
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv


class MetaPolicy:
    """
    Meta Policy Layer (Low-frequency strategic decisions)
    Determines optimal trading parameters based on market regime
    """

    def __init__(self, state_dim: int, action_dim: int, config: Optional[Dict] = None):
        """
        Initialize Meta Policy

        Args:
            state_dim: Dimension of state space (market features)
            action_dim: Dimension of action space (trading parameters)
            config: Configuration dictionary
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}

        # State space: market regime features
        # - Volatility percentile
        # - Trend strength
        # - Volume profile
        # - Portfolio metrics (Sharpe, drawdown)

        # Action space: trading parameters
        # - Volume threshold multiplier [1.0, 2.0]
        # - MA period [5, 100]
        # - RSI thresholds [20, 80]

        self.model = None
        self.current_parameters = self._get_default_parameters()

    def _get_default_parameters(self) -> Dict:
        """Get default trading parameters"""
        return {
            'volume_multiplier': 1.4,
            'volume_window': 55,
            'ma_period': 9,
            'rsi_period': 14,
            'rsi_oversold': 30,
            'rsi_overbought': 70,
        }

    def create_model(self, env):
        """
        Create PPO model for meta policy

        Args:
            env: Gym environment
        """
        self.model = PPO(
            'MlpPolicy',
            env,
            learning_rate=self.config.get('learning_rate', 3e-4),
            gamma=self.config.get('gamma', 0.99),
            gae_lambda=self.config.get('gae_lambda', 0.95),
            clip_range=self.config.get('clip_range', 0.2),
            verbose=1,
            tensorboard_log="./logs/meta_policy/"
        )

    def select_parameters(self, state: np.ndarray) -> Dict:
        """
        Select trading parameters based on market state

        Args:
            state: Market state features

        Returns:
            Dictionary of trading parameters
        """
        if self.model is None:
            return self.current_parameters

        # Get action from model
        action, _ = self.model.predict(state, deterministic=True)

        # Convert action to parameters
        parameters = self._action_to_parameters(action)

        self.current_parameters = parameters
        return parameters

    def _action_to_parameters(self, action: np.ndarray) -> Dict:
        """
        Convert continuous action to discrete parameters

        Args:
            action: Continuous action vector

        Returns:
            Trading parameters dictionary
        """
        # Assuming action is normalized [-1, 1] or [0, 1]
        # Map to parameter ranges

        parameters = {
            'volume_multiplier': 1.0 + action[0] * 1.0,  # [1.0, 2.0]
            'volume_window': int(20 + action[1] * 80),   # [20, 100]
            'ma_period': int(5 + action[2] * 45),         # [5, 50]
            'rsi_period': int(7 + action[3] * 14),        # [7, 21]
            'rsi_oversold': 20 + action[4] * 15,          # [20, 35]
            'rsi_overbought': 65 + action[5] * 15,        # [65, 80]
        }

        return parameters

    def train(self, total_timesteps: int = 100000):
        """Train the meta policy"""
        if self.model is not None:
            self.model.learn(total_timesteps=total_timesteps)

    def save(self, path: str):
        """Save model"""
        if self.model is not None:
            self.model.save(path)

    def load(self, path: str):
        """Load model"""
        self.model = PPO.load(path)


class ExecutionPolicy:
    """
    Execution Policy Layer (High-frequency tactical execution)
    Generates actual buy/sell signals using parameters from Meta Policy
    """

    def __init__(self, state_dim: int, action_dim: int, config: Optional[Dict] = None):
        """
        Initialize Execution Policy

        Args:
            state_dim: Dimension of state space (market + parameter features)
            action_dim: Dimension of action space (trading actions)
            config: Configuration dictionary
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}

        # State space: market features + meta parameters
        # - Price features (OHLCV, indicators)
        # - Volume features
        # - Order book imbalance
        # - Current parameters from meta policy

        # Action space: trading actions
        # - Position size [-1, 1] (short to long)
        # - Entry timing [0, 1]

        self.model = None
        self.meta_parameters = {}

    def create_model(self, env):
        """
        Create SAC model for execution policy

        Args:
            env: Gym environment
        """
        self.model = SAC(
            'MlpPolicy',
            env,
            learning_rate=self.config.get('learning_rate', 1e-4),
            gamma=self.config.get('gamma', 0.95),
            tau=self.config.get('tau', 0.005),
            buffer_size=self.config.get('buffer_size', 1000000),
            verbose=1,
            tensorboard_log="./logs/execution_policy/"
        )

    def set_meta_parameters(self, parameters: Dict):
        """
        Set parameters from meta policy

        Args:
            parameters: Trading parameters from meta policy
        """
        self.meta_parameters = parameters

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """
        Select trading action

        Args:
            state: Market state (includes meta parameters)

        Returns:
            Trading action [position_size, entry_timing]
        """
        if self.model is None:
            return np.array([0.0, 0.0])

        action, _ = self.model.predict(state, deterministic=False)
        return action

    def train(self, total_timesteps: int = 100000):
        """Train the execution policy"""
        if self.model is not None:
            self.model.learn(total_timesteps=total_timesteps)

    def save(self, path: str):
        """Save model"""
        if self.model is not None:
            self.model.save(path)

    def load(self, path: str):
        """Load model"""
        self.model = SAC.load(path)


class HRLAgent:
    """
    Hierarchical RL Agent
    Coordinates Meta Policy and Execution Policy
    """

    def __init__(
        self,
        meta_state_dim: int,
        meta_action_dim: int,
        exec_state_dim: int,
        exec_action_dim: int,
        config: Optional[Dict] = None
    ):
        """
        Initialize HRL Agent

        Args:
            meta_state_dim: Meta policy state dimension
            meta_action_dim: Meta policy action dimension
            exec_state_dim: Execution policy state dimension
            exec_action_dim: Execution policy action dimension
            config: Configuration dictionary
        """
        self.config = config or {}

        # Initialize policies
        self.meta_policy = MetaPolicy(
            meta_state_dim,
            meta_action_dim,
            config.get('meta_policy', {})
        )

        self.execution_policy = ExecutionPolicy(
            exec_state_dim,
            exec_action_dim,
            config.get('execution_policy', {})
        )

        # Update intervals
        self.meta_update_interval = config.get('meta_update_interval', 24)  # hours
        self.exec_update_interval = config.get('exec_update_interval', 1)   # minutes

        self.steps_since_meta_update = 0

    def act(
        self,
        meta_state: np.ndarray,
        exec_state: np.ndarray,
        force_meta_update: bool = False
    ) -> Tuple[np.ndarray, Dict]:
        """
        Take action using hierarchical policy

        Args:
            meta_state: State for meta policy
            exec_state: State for execution policy
            force_meta_update: Force meta policy update

        Returns:
            Tuple of (action, parameters)
        """
        # Update meta policy if needed
        if force_meta_update or self.steps_since_meta_update >= self.meta_update_interval:
            parameters = self.meta_policy.select_parameters(meta_state)
            self.execution_policy.set_meta_parameters(parameters)
            self.steps_since_meta_update = 0
        else:
            parameters = self.meta_policy.current_parameters
            self.steps_since_meta_update += 1

        # Get execution action
        action = self.execution_policy.select_action(exec_state)

        return action, parameters

    def train_meta_policy(self, env, timesteps: int = 100000):
        """Train meta policy"""
        self.meta_policy.create_model(env)
        self.meta_policy.train(timesteps)

    def train_execution_policy(self, env, timesteps: int = 100000):
        """Train execution policy"""
        self.execution_policy.create_model(env)
        self.execution_policy.train(timesteps)

    def train_hierarchical(
        self,
        meta_env,
        exec_env,
        meta_timesteps: int = 100000,
        exec_timesteps: int = 500000,
        alternating_updates: bool = True
    ):
        """
        Train both policies hierarchically

        Args:
            meta_env: Environment for meta policy
            exec_env: Environment for execution policy
            meta_timesteps: Timesteps for meta policy training
            exec_timesteps: Timesteps for execution policy training
            alternating_updates: Alternate between meta and execution training
        """
        if alternating_updates:
            # Alternate training
            meta_batch = meta_timesteps // 10
            exec_batch = exec_timesteps // 10

            for i in range(10):
                print(f"\n=== Training iteration {i+1}/10 ===")

                # Train meta policy
                print("Training Meta Policy...")
                self.train_meta_policy(meta_env, meta_batch)

                # Train execution policy with updated meta parameters
                print("Training Execution Policy...")
                self.train_execution_policy(exec_env, exec_batch)

        else:
            # Sequential training
            print("Training Meta Policy...")
            self.train_meta_policy(meta_env, meta_timesteps)

            print("Training Execution Policy...")
            self.train_execution_policy(exec_env, exec_timesteps)

    def save(self, base_path: str):
        """Save both policies"""
        self.meta_policy.save(f"{base_path}_meta")
        self.execution_policy.save(f"{base_path}_exec")

    def load(self, base_path: str):
        """Load both policies"""
        self.meta_policy.load(f"{base_path}_meta")
        self.execution_policy.load(f"{base_path}_exec")


if __name__ == "__main__":
    # Example usage
    print("Creating HRL Agent...")

    agent = HRLAgent(
        meta_state_dim=20,    # Market regime features
        meta_action_dim=6,     # Trading parameters
        exec_state_dim=50,     # Detailed market features + parameters
        exec_action_dim=2,     # Position size, entry timing
        config={
            'meta_update_interval': 24,  # Update parameters every 24 hours
            'exec_update_interval': 1,    # Execute every minute
        }
    )

    # Simulate state
    meta_state = np.random.randn(20)
    exec_state = np.random.randn(50)

    # Get action
    action, parameters = agent.act(meta_state, exec_state)

    print(f"\nMeta Parameters: {parameters}")
    print(f"Execution Action: {action}")

    # Note: Actual training requires proper Gym environments
    # See trading_env.py for environment implementation
