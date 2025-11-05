# HATS 시스템 아키텍처 상세 문서

## 목차
1. [시스템 개요](#시스템-개요)
2. [계층별 상세 설계](#계층별-상세-설계)
3. [데이터 흐름](#데이터-흐름)
4. [모델 아키텍처](#모델-아키텍처)
5. [의사결정 프로세스](#의사결정-프로세스)
6. [확장성 및 성능](#확장성-및-성능)

---

## 시스템 개요

HATS(Hierarchical Adaptive Trading System)는 두 연구를 통합한 계층적 강화학습 기반 암호화폐 자동매매 시스템입니다.

### 설계 원칙

1. **계층적 의사결정**: 전략적 파라미터 선택과 전술적 실행 분리
2. **적응성**: 시장 체제 변화에 자동 적응
3. **안전성**: 다층 리스크 관리 시스템
4. **확장성**: 멀티 에셋, 멀티 전략 지원
5. **설명가능성**: 모델 결정에 대한 해석 가능성

---

## 계층별 상세 설계

### Layer 0: 데이터 수집 계층

#### 0.1 OHLCV Collector
```python
# 기능
- 거래소 API를 통한 OHLCV 데이터 수집
- 다중 시간대 지원 (1m, 5m, 15m, 1h, 4h, 1d)
- 히스토리컬 데이터 백필
- 실시간 스트리밍

# 기술 스택
- ccxt: 거래소 통합 라이브러리
- pandas: 데이터 처리
- 지원 거래소: Binance, Bybit, Coinbase, Kraken
```

#### 0.2 OrderBook Collector
```python
# 기능
- Level 1/2/3 호가창 데이터 수집
- 호가 스프레드 계산
- 매수/매도 불균형 측정
- 마이크로프라이스 계산
- 호가창 깊이 분석

# 계산 지표
- Bid-Ask Spread
- Order Imbalance = (BidVol - AskVol) / (BidVol + AskVol)
- Microprice = (BidPrice * AskVol + AskPrice * BidVol) / (BidVol + AskVol)
```

#### 0.3 OnChain Collector
```python
# 기능
- 블록체인 네트워크 지표 수집
- Glassnode API 통합

# 주요 지표
- Active Addresses: 네트워크 활동도
- Exchange Net Flow: 거래소 순유입/유출
- NVT Ratio: 네트워크 가치 대비 거래량
- MVRV Ratio: 시장가치 대비 실현가치
- SOPR: 지출 산출 이익률
- Supply in Profit: 수익 상태 공급량 비율
```

#### 0.4 Sentiment Collector
```python
# 기능
- 소셜 미디어 감성 분석
- 뉴스 감성 분석
- Fear & Greed Index

# 데이터 소스
- Twitter/X API
- Reddit API (r/cryptocurrency, r/bitcoin)
- NewsAPI (crypto news)
- Alternative.me (Fear & Greed Index)

# NLP 모델
- FinBERT: 금융 특화 BERT
- 키워드 기반 분석 (fallback)
```

### Layer 1: 특징 공학 계층

#### 1.1 기술적 지표 (150+ indicators)

```python
# 추세 지표
- SMA: 단순이동평균 (20, 50, 100, 200)
- EMA: 지수이동평균 (9, 21, 55)
- MACD: 이동평균수렴확산 (12, 26, 9)
- ADX: 평균방향지수 (14)

# 모멘텀 지표
- RSI: 상대강도지수 (14, 30, 200)
- Stochastic: 스토캐스틱 (14, 3, 3)
- ROC: 변화율 (10)
- CCI: 상품채널지수 (20)

# 변동성 지표
- ATR: 평균진실범위 (14)
- Bollinger Bands: 볼린저밴드 (20, 2)
- Keltner Channel: 켈트너채널
- Donchian Channel: 돈치안채널

# 거래량 지표
- OBV: 누적거래량
- CMF: 현금흐름지수 (20)
- VWAP: 거래량가중평균가격
```

#### 1.2 파생 특징

```python
# 가격 특징
- Returns: 수익률
- Log Returns: 로그 수익률
- Price Change %: 가격 변화율
- HL Range: 고가-저가 범위
- Candlestick Features: 캔들스틱 패턴

# 거래량 특징
- Volume MA: 거래량 이동평균
- Volume Ratio: 거래량 비율
- Volume Std: 거래량 표준편차
- Volume-Price Trend: 거래량-가격 추세

# 시간 특징
- Hour (cyclical encoding)
- Day of Week (cyclical encoding)
- Day of Month
- Month

# 시장 미세구조
- Spread Proxy
- Trade Intensity
- Order Flow Imbalance
```

### Layer 2: 딥러닝 모델 계층

#### 2.1 CNN 브랜치

```python
# 구조
Input: (batch, features, sequence)
│
├─ Conv1D(64 filters, kernel=5)
│  └─ BatchNorm + ReLU + Dropout(0.3)
│
├─ Conv1D(128 filters, kernel=5)
│  └─ BatchNorm + ReLU + Dropout(0.3)
│
├─ Conv1D(256 filters, kernel=5)
│  └─ BatchNorm + ReLU + Dropout(0.3)
│
└─ Global Average Pooling → (batch, 256)

# 역할
- 지역적 패턴 인식 (캔들스틱 패턴)
- 공간적 특징 추출
- 지지/저항 수준 감지
```

#### 2.2 LSTM 브랜치

```python
# 구조
Input: (batch, sequence, features)
│
├─ LSTM(128 units, 2 layers)
│  └─ Dropout(0.2)
│
└─ Last Hidden State → (batch, 128)

# 역할
- 시간적 종속성 모델링
- 단기 기억 (추세, 모멘텀)
- 순차 패턴 인식
```

#### 2.3 Transformer 브랜치

```python
# 구조
Input: (batch, sequence, features)
│
├─ Linear Projection → (batch, sequence, 256)
│
├─ Positional Encoding
│
├─ Transformer Encoder (4 layers)
│  ├─ Multi-Head Attention (8 heads)
│  ├─ Feed-Forward Network (dim=1024)
│  └─ Layer Norm + Dropout(0.1)
│
└─ Last Token → (batch, 256)

# 역할
- 장기 의존성 포착
- Attention 메커니즘으로 중요 시점 식별
- 글로벌 컨텍스트 이해
```

#### 2.4 Fusion Layer

```python
# 구조
Input: Concat[CNN(256), LSTM(128), Transformer(256)]
│     └─ (batch, 640)
│
├─ Dense(256) + ReLU + Dropout(0.2)
│
├─ Dense(128) + ReLU + Dropout(0.2)
│
└─ Dense(output_size)

# 역할
- 세 브랜치의 출력 통합
- 최종 예측 생성
```

### Layer 3: 계층적 강화학습 계층

#### 3.1 메타 정책 (Meta Policy)

```python
# 알고리즘: PPO (Proximal Policy Optimization)

# State Space (차원: 20)
{
    'volatility_percentile': float,      # 변동성 백분위수
    'trend_strength': float,             # 추세 강도 (-1 to 1)
    'volume_profile': float,             # 거래량 프로파일
    'sharpe_ratio_30d': float,          # 30일 샤프 비율
    'max_drawdown_30d': float,          # 30일 최대 낙폭
    'win_rate_30d': float,              # 30일 승률
    'market_regime': int,               # 시장 체제 (0-4)
    # ... 기타 포트폴리오 지표
}

# Action Space (차원: 6) - Continuous
{
    'volume_multiplier': [1.0, 2.0],    # 거래량 임계값 승수
    'volume_window': [20, 100],         # 거래량 윈도우
    'ma_period': [5, 50],               # 이동평균 기간
    'rsi_period': [7, 21],              # RSI 기간
    'rsi_oversold': [20, 35],           # RSI 과매도 임계값
    'rsi_overbought': [65, 80],         # RSI 과매수 임계값
}

# Reward Function
R_meta = α * Sharpe_ratio + β * (1 - Drawdown) + γ * Win_rate
where: α=0.5, β=0.3, γ=0.2

# 업데이트 주기: 24시간
# 학습률: 3e-4
# Discount Factor (γ): 0.99
```

#### 3.2 실행 정책 (Execution Policy)

```python
# 알고리즘: SAC (Soft Actor-Critic)

# State Space (차원: 50)
{
    # 시장 특징 (40)
    'price_features': [...],            # OHLCV, 기술적 지표
    'volume_features': [...],           # 거래량 지표
    'orderbook_imbalance': float,       # 호가창 불균형
    'technical_indicators': [...],      # RSI, MACD, etc.

    # 메타 파라미터 (6)
    'meta_params': {
        'volume_multiplier': float,
        'volume_window': int,
        'ma_period': int,
        'rsi_period': int,
        'rsi_oversold': float,
        'rsi_overbought': float,
    },

    # 포지션 상태 (4)
    'current_position': float,          # 현재 포지션
    'unrealized_pnl': float,           # 미실현 손익
    'position_duration': int,           # 포지션 유지 기간
    'entry_price': float,              # 진입 가격
}

# Action Space (차원: 2) - Continuous
{
    'position_size': [-1.0, 1.0],      # -1: full short, 0: flat, +1: full long
    'entry_timing': [0.0, 1.0],        # 0: wait, 1: execute now
}

# Reward Function
R_exec = PnL_t - λ * |position_size| - μ * transaction_cost
where: λ=0.01 (position penalty), μ=1.0 (cost weight)

# 업데이트 주기: 1분
# 학습률: 1e-4
# Discount Factor (γ): 0.95
# Replay Buffer: 1,000,000
```

### Layer 4: 리스크 관리 계층

#### 4.1 포지션 사이징

```python
# Kelly Criterion
f* = (p * b - q) / b
where:
    p = win rate
    q = 1 - p
    b = avg_win / avg_loss

# Fractional Kelly (recommended for crypto)
position_size = Kelly_full * 0.25

# 제약 조건
- Max position per asset: 10% of portfolio
- Max leverage: 1x (default), 2x (absolute max)
- Max correlated exposure: 30%
```

#### 4.2 스탑로스

```python
# ATR-based Dynamic Stop Loss
stop_distance = ATR_14 * 2.5

# Trailing Stop
trailing_stop = entry_price * (1 - stop_percent)
if price > max_price:
    trailing_stop = max_price * (1 - stop_percent)

# Time-based Stop
if holding_duration > 24_hours and pnl < 0:
    close_position()
```

#### 4.3 드로다운 관리

```python
# 일일 손실 한도
if daily_loss > capital * 0.035:
    stop_all_trading()
    send_alert("Daily loss limit reached")

# 최대 드로다운
if drawdown > 0.15:
    close_all_positions()
    shutdown_system()
    send_alert("Max drawdown exceeded - system shutdown")

# 연속 손실
if consecutive_losses >= 3:
    pause_trading(duration='1 hour')
    send_alert("Consecutive losses - pausing")
```

#### 4.4 서킷 브레이커

```python
# 극단적 변동성
if abs(price_change_1m) > 0.05:
    halt_trading()
    wait_for_stability()

# 거래소 장애
if exchange_ping > threshold or api_error:
    close_positions()
    switch_to_backup_exchange()

# 긴급 상황
if drawdown > 0.20:
    emergency_close_all()
    disable_system()
```

---

## 데이터 흐름

### 실시간 트레이딩 플로우

```
1. 데이터 수집 (매 분)
   ↓
2. 특징 공학
   - 기술적 지표 계산
   - 호가창 특징 추출
   - 온체인/감성 데이터 병합
   ↓
3. 딥러닝 예측
   - Hybrid Model 추론
   - 가격 방향 예측
   ↓
4. 메타 정책 업데이트 (24시간마다)
   - 시장 체제 분석
   - 최적 파라미터 선택
   ↓
5. 실행 정책 결정 (매 분)
   - 메타 파라미터 활용
   - 매매 신호 생성
   ↓
6. 리스크 검사
   - 포지션 크기 검증
   - 드로다운 체크
   - 서킷 브레이커 확인
   ↓
7. 주문 실행
   - 거래소 API 호출
   - 주문 확인
   ↓
8. 모니터링 및 로깅
   - 성과 기록
   - 알림 전송
```

---

## 의사결정 프로세스

### 예시: BTC/USDT 매수 결정

```python
# Step 1: 데이터 수집
ohlcv = collect_ohlcv('BTC/USDT', '1h')
orderbook = collect_orderbook('BTC/USDT')
onchain = collect_onchain('BTC')
sentiment = collect_sentiment('bitcoin')

# Step 2: 특징 공학
features = engineer.create_feature_matrix(
    ohlcv, orderbook, onchain, sentiment
)
# features.shape = (1000, 150)  # 1000 시간, 150 특징

# Step 3: 딥러닝 예측
sequence = features[-100:].values  # 최근 100 시간
prediction = hybrid_model.predict(sequence)
# prediction = 0.75 (75% 상승 확률)

# Step 4: 메타 정책 (24시간마다)
if hours_since_meta_update >= 24:
    market_state = extract_market_regime(features)
    # market_state = {
    #     'volatility_percentile': 0.65,
    #     'trend_strength': 0.4,
    #     'sharpe_30d': 1.8,
    #     ...
    # }

    meta_params = meta_policy.select_parameters(market_state)
    # meta_params = {
    #     'volume_multiplier': 1.6,
    #     'volume_window': 62,
    #     'ma_period': 12,
    #     'rsi_oversold': 28,
    #     'rsi_overbought': 72
    # }

# Step 5: 실행 정책
exec_state = combine_features_and_params(features, meta_params)
action = execution_policy.select_action(exec_state)
# action = [0.5, 0.8]  # position_size=0.5, entry_timing=0.8

# Step 6: 리스크 검사
capital = 10000
price = 50000
stop_loss = price * 0.97  # 3% stop

position_size = position_sizer.calculate_position_size(
    capital, price, stop_loss,
    win_rate=0.60, avg_win=2000, avg_loss=1000
)
# position_size = 0.08 BTC (8% of capital)

# Validate
if position_size * price > capital * 0.10:  # Max 10% per asset
    position_size = capital * 0.10 / price

if daily_loss > capital * 0.035:  # Daily loss limit
    position_size = 0

# Step 7: 실행
if action[1] > 0.7 and prediction > 0.6:
    place_order(
        symbol='BTC/USDT',
        side='buy',
        amount=position_size,
        stop_loss=stop_loss
    )
```

---

## 확장성 및 성능

### 성능 최적화

#### 1. 데이터 처리
- **벡터화**: NumPy/Pandas 연산 활용
- **병렬 처리**: 다중 자산 동시 처리
- **캐싱**: 자주 사용되는 계산 결과 캐시
- **배치 처리**: 다중 시간대 데이터 일괄 처리

#### 2. 모델 추론
- **모델 양자화**: FP16/INT8 추론
- **배치 추론**: 다중 자산 동시 추론
- **모델 프루닝**: 중요도 낮은 가중치 제거
- **ONNX 변환**: 최적화된 런타임

#### 3. 메모리 관리
- **슬라이딩 윈도우**: 고정 크기 데이터 버퍼
- **온디스크 저장**: 히스토리컬 데이터
- **압축**: 오래된 데이터 압축 저장

### 확장성

#### 1. 멀티 에셋
```python
# 병렬 처리
assets = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT']
with ThreadPoolExecutor(max_workers=len(assets)) as executor:
    futures = [
        executor.submit(process_asset, asset)
        for asset in assets
    ]
    results = [f.result() for f in futures]
```

#### 2. 멀티 전략
```python
# 전략 앙상블
strategies = ['trend', 'mean_reversion', 'momentum']
signals = {
    strategy: generate_signal(strategy, data)
    for strategy in strategies
}
final_signal = combine_signals(signals, weights=[0.4, 0.3, 0.3])
```

#### 3. 분산 학습
```python
# Ray를 사용한 분산 강화학습
import ray
from ray import tune

@ray.remote
def train_agent(config):
    agent = HRLAgent(config)
    agent.train()
    return agent.evaluate()

# 병렬 하이퍼파라미터 탐색
analysis = tune.run(
    train_agent,
    config={
        "learning_rate": tune.grid_search([1e-4, 3e-4, 1e-3]),
        "gamma": tune.grid_search([0.95, 0.99]),
    }
)
```

---

## 모니터링 및 유지보수

### 실시간 모니터링

```python
# 성과 지표
- Sharpe Ratio (30/90일 롤링)
- Maximum Drawdown
- Win Rate
- Profit Factor
- Calmar Ratio
- VAR (Value at Risk)

# 시스템 상태
- API 응답 시간
- 모델 추론 시간
- 메모리 사용량
- CPU 사용량

# 알림 조건
- 일일 손실 > 3%
- 드로다운 > 10%
- 연속 손실 >= 3
- API 에러
- 시스템 중단
```

### 로깅

```python
# 구조화된 로그
{
    "timestamp": "2025-01-01T10:30:00Z",
    "level": "INFO",
    "event": "order_executed",
    "data": {
        "symbol": "BTC/USDT",
        "side": "buy",
        "amount": 0.1,
        "price": 50000,
        "meta_params": {...},
        "model_prediction": 0.75
    }
}
```

---

## 보안 및 안전

### API 키 관리
- 환경 변수 사용
- 읽기 전용 키 사용 (가능한 경우)
- IP 화이트리스트
- 정기적인 키 로테이션

### 주문 검증
- 더블 체크 메커니즘
- 최대 주문 크기 제한
- 가격 슬리피지 검증
- 주문 확인 후 로깅

### 재해 복구
- 정기적인 백업
- 페일오버 메커니즘
- 롤백 프로시저
- 긴급 중단 절차

---

## 결론

HATS는 최신 딥러닝과 강화학습 기술을 결합한 포괄적인 암호화폐 자동매매 시스템입니다. 계층적 의사결정 구조를 통해 전략적 파라미터 최적화와 전술적 실행을 분리하고, 엄격한 리스크 관리를 통해 안전한 거래를 보장합니다.

핵심 강점:
- 🧠 **적응성**: 시장 변화에 자동 적응
- 🛡️ **안전성**: 다층 리스크 관리
- 📊 **정확성**: 하이브리드 딥러닝 예측
- ⚡ **효율성**: 최적화된 성능
- 🔧 **확장성**: 멀티 에셋/전략 지원

이 아키텍처는 교육 및 연구 목적으로 설계되었으며, 실제 운영 환경에 배포하기 전에 철저한 테스트와 검증이 필요합니다.
