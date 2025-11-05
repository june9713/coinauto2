다음은 연구 1 입니다

# 암호화폐 자동매매를 위한 AI 시스템 설계: 완전 가이드

최신 연구(2024-2025)에 따르면, 신경망이 차트 데이터로부터 직접 매매 파라미터를 학습하는 시스템 구축이 현실화되었습니다. [QuantInsti](https://blog.quantinsti.com/walk-forward-optimization-introduction/) 이 보고서는 CNN, LSTM, 트랜스포머, 강화학습을 활용하여 "55캔들", "1.4배", "9캔들 이동평균" 같은 파라미터를 자동으로 결정하는 시스템 설계 방법을 제시합니다. 핵심은 단순 가격 예측이 아닌, **파라미터 자체를 학습하고 그 유의미성을 검증하는 메커니즘**입니다.

## 최신 딥러닝 아키텍처와 트레이딩 적용

### 하이브리드 모델의 우세

2024-2025년 연구에서 **CNN-LSTM 하이브리드 모델**이 단일 아키텍처보다 일관되게 우수한 성능을 보입니다. [arXiv +3](https://arxiv.org/html/2506.22055v1) CNN은 차트 패턴에서 공간적 특징을 추출하고, LSTM은 시간적 종속성을 포착합니다. [SpringerOpen +8](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4) 대표적 성과로 **Helformer 모델**(2025년 1월)은 Holt-Winters 지수 평활과 트랜스포머를 결합하여 **925%의 수익률**(매수-보유 전략 277% 대비)과 **샤프 비율 18.06**을 달성했습니다. [SpringerOpen](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4) 특히 15개 암호화폐에 재학습 없이 적용 가능한 전이학습 능력을 보였습니다. [SpringerOpen](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4) [springeropen](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4)

**Attention 기반 CNN-LSTM(ACLMC)** 모델은 다중 시간대(분봉, 시봉, 일봉) 데이터를 처리하는 멀티헤드 CNN과 LSTM을 attention 메커니즘으로 동적 가중치 부여합니다. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417422006170) [arXiv](https://arxiv.org/html/2508.02356v1) 이는 시장 상황에 따라 중요 특징을 자동 선택합니다. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417423020225) 변동성 높은 시기엔 호가창과 분봉 데이터 가중치를 높이고, 추세장에선 일봉과 감성 데이터를 강조합니다. [arXiv](https://arxiv.org/html/2508.02356v1)

### 트랜스포머 모델의 진화

기본 트랜스포머는 금융 시계열용 특화 변종으로 대체되고 있습니다. **Temporal Fusion Transformer(TFT)**는 온체인 지표(SOPR, TVL, 활성 주소), 기술적 지표(RSI, MACD), 감성 지표(공포탐욕지수)를 통합합니다. [MDPI +3](https://www.mdpi.com/2079-8954/13/6/474) **Informer**는 효율적인 self-attention으로 긴 시퀀스를 다루며 ARIMA 모델보다 우수한 성과를 냅니다. **Autoformer**는 실용성 측면에서 최고 샤프 비율과 칼마 비율을 보이며, **Pyraformer**는 정확도와 속도에서 최적 균형을 보입니다. [GitHub +3](https://github.com/AndrzejMiskow/TradeAI-Advancing-Algorithmic-Trading-Systems-with-Time-Series-Transformer-for-Cryptocurrency-Data)

2024년 연구에 따르면, **Enhanced CNN-LSTM with VAE**는 R²=0.99, MAE=0.008을 달성하며 SHAP를 통한 예측 해석 가능성을 제공합니다. [ScienceDirect +2](https://sciencedirect.com/science/article/pii/S1544612324008766) Conv-LSTM은 비트코인, 도지코인, 이더리움, 라이트코인 전반에서 최고 정확도를 보였습니다. [ResearchGate](https://www.researchgate.net/publication/348650921_An_Advanced_CNN-LSTM_Model_for_Cryptocurrency_Forecasting) [arXiv](https://arxiv.org/html/2405.11431v1)

### 파라미터를 학습하는 신경망

신경망이 고정 파라미터가 아닌 **최적 파라미터 자체를 학습**하는 접근법이 핵심입니다. **Double Deep Q-Network(DDQN)**으로 RSI 지표의 과매수/과매도 임계값을 최적화한 연구(2023)는 샤프 비율 보상 함수를 사용한 DDQN이 베이지안 최적화보다 우수하고 **5.83배 빠른** 실행 속도를 보였습니다. [MDPI](https://www.mdpi.com/1999-4893/16/1/23) [ResearchGate](https://www.researchgate.net/publication/333107392_A_Deep_Reinforcement_Learning_Approach_for_Automated_Cryptocurrency_Trading) 모델은 Q-함수를 근사하는 신경망으로, 상태는 시장 조건, 행동은 파라미터 값, 보상은 누적 수익률입니다.

**Elman 신경망**은 최적 이동평균 윈도우 크기를 학습하며, [ResearchGate](https://www.researchgate.net/publication/220838445_Implementing_an_Intelligent_Moving_Average_with_a_Neural_Network) **XGBoost + DDQN** 2단계 접근법은 먼저 XGBoost로 중요 특징을 선택한 후 DDQN이 선택된 특징으로 매매 신호를 생성합니다. 블록체인 변수가 결정적 통찰을 제공함을 확인했습니다. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494625003400)

## 파라미터 최적화 기법

### 메타러닝과 NAS

**메타러닝(Meta-learning)**은 모델이 "학습하는 법을 학습"하도록 합니다. [Goml](https://www.goml.io/blog/meta-learning-learning-to-learn) [arxiv](https://arxiv.org/abs/1803.02999) MAML(Model-Agnostic Meta-Learning)은 다양한 시장 시나리오(상승장, 하락장, 고변동성, 저변동성)에서 학습하여 새로운 시장 체제에 적은 그래디언트 스텝으로 빠르게 적응합니다. [Medium](https://medium.com/@sanderink.ursina/continuous-adaptation-in-non-stationary-reinforcement-learning-0860f33e1e73) [Wiley Online Library](https://onlinelibrary.wiley.com/doi/10.1155/2024/6176898) **Neural Architecture Search(NAS)**는 트레이딩 모델 아키텍처와 하이퍼파라미터를 자동 설계합니다. [Wikipedia](https://en.wikipedia.org/wiki/Neural_architecture_search) [O’Reilly Media](https://www.oreilly.com/content/what-is-neural-architecture-search/)

### 유전 알고리즘과 베이지안 최적화

**유전 알고리즘(GA)**은 "55캔들", "1.4배 승수", "9캔들 이동평균" 같은 파라미터를 진화시킵니다. 개체군 기반 탐색으로 전역 최적값 발견 가능성이 높습니다. [ScienceDirect +2](https://www.sciencedirect.com/science/article/abs/pii/S1059056024003307) **베이지안 최적화**(Gaussian Processes, TPE, SMAC)는 하이퍼파라미터 튜닝에 효율적입니다. [Huawei Cloud](https://support.huaweicloud.com/intl/en-us/develop-modelarts/develop-modelarts-0033.html) [springeropen](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4) Optuna, Hyperopt, Ray Tune 같은 라이브러리가 이를 구현합니다. [SpringerOpen +2](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01135-4)

Jesse 프레임워크는 Optuna 통합으로 간단한 탐색 공간 정의를 제공합니다: [PyPI](https://pypi.org/project/jesse/)
```python
def hyperparameters(self):
    return [
        {'name': 'slow_sma_period', 'type': int, 'min': 150, 'max': 210},
        {'name': 'fast_sma_period', 'type': int, 'min': 20, 'max': 100}
    ]
```

Freqtrade의 Hyperopt는 광범위한 탐색 공간과 병렬 실행을 지원하며, 강화학습 모델의 자동 하이퍼파라미터 튜닝을 제공합니다. [freqtrade](https://www.freqtrade.io/en/stable/hyperopt/)

## 강화학습 시스템 설계

### 표준 RL 알고리즘

암호화폐 트레이딩에 적용되는 주요 알고리즘:
- **DQN**: 가치 기반, 이산 행동 공간
- **DDPG/TD3**: Actor-Critic, 연속 행동(포지션 크기 조정)
- **PPO**: 안정적 정책 최적화, 가장 널리 사용
- **SAC**: 엔트로피 최대화로 탐험 장려, 변동성 높은 시장에 적합
- **A3C**: 비동기 학습, 다중 환경 병렬 실행 [ScienceDirect +7](https://www.sciencedirect.com/science/article/abs/pii/S0020025520304692)

이들은 "55캔들", "1.4배" 같은 파라미터를 실시간으로 조정하며, 보상 함수는 샤프 비율, 이익, 위험 조정 수익률을 사용합니다. [MDPI](https://www.mdpi.com/2076-3417/11/23/11208) 핵심은 **언제, 어떻게 전략 파라미터를 조정할지** 학습하는 것입니다.

### 계층적 강화학습(HRL)

**Hierarchical RL**은 단계적 의사결정에 적합합니다. [arXiv](https://arxiv.org/html/2511.00190) 고수준 정책은 전략 선택(추세추종, 평균회귀, 모멘텀), 저수준 정책은 파라미터 미세 조정을 담당합니다. [GeeksforGeeks](https://www.geeksforgeeks.org/artificial-intelligence/hierarchical-reinforcement-learning-hrl-in-ai/) Options Framework, HAM, MAXQ 같은 구조가 있습니다. [Towards Data Science +3](https://towardsdatascience.com/hierarchical-reinforcement-learning-56add31a21ab/)

예를 들어, 고수준 에이전트가 "현재 추세장"이라 판단하면 저수준 에이전트가 이동평균 윈도우를 길게 조정(50→100)하고, "레인지장"이면 짧게 조정(50→20)합니다. 이는 시장 체제 변화에 적응적으로 대응합니다.

## 오픈소스 트레이딩 프레임워크

### Tier 1: 프로덕션급 ML 지원

**Freqtrade + FreqAI** (종합 평점 9.5/10)
- **최강점**: 프로덕션 암호화폐 트레이딩에 최적화된 RL/지도학습 프레임워크 [Medium](https://medium.com/@lufeiy/freqtrade-uncovered-how-machine-learning-powers-open-source-crypto-trading-25b1eab16ad9)
- **신경망 지원**: PyTorch 완전 통합, LSTM/CNN 예제 포함, 커스텀 아키텍처 지원, stable_baselines3 기반 RL [DeepWiki +2](https://deepwiki.com/freqtrade/freqtrade/5.1-freqai-machine-learning)
- **파라미터 학습**: 자동 하이퍼파라미터 최적화, 특징 공학 파이프라인, 지속 학습
- **프로덕션 준비도**: 실전 검증됨, 리스크 관리 내장, 2024년 활발한 업데이트 [Medium](https://medium.com/@lufeiy/freqtrade-uncovered-how-machine-learning-powers-open-source-crypto-trading-25b1eab16ad9) [Qmr](https://www.qmr.ai/best-backtesting-library-for-python/)
- **FreqAI 컴포넌트**:
  - IFreqaiModel: 핵심 ML 모델 인터페이스
  - FreqaiDataKitchen: 데이터 처리 및 특징 공학
  - FreqaiDataDrawer: 모델 지속성
  - Tensorboard 통합으로 학습 시각화 [freqtrade](https://www.freqtrade.io/en/2024.1/freqai-reinforcement-learning/)
  - 자동 데이터 정규화, 이상치 제거, PCA 차원 축소 [DeepWiki](https://deepwiki.com/freqtrade/freqtrade/5.1-freqai-machine-learning) [Freqtrade](https://docs.freqtrade.io/en/2024.11/freqai-developers/)

**FinRL** (종합 평점 9/10)
- **최강점**: 연구급 RL 시스템, 포트폴리오 최적화 [Readthedocs](https://finrl.readthedocs.io/en/latest/index.html)
- **신경망 지원**: 다중 RL 알고리즘(PPO, SAC, TD3, A2C, DDPG), 모든 PyTorch/TensorFlow 아키텍처 [GitHub +3](https://github.com/AI4Finance-Foundation/FinRL)
- **3계층 구조**:
  1. Application Layer: 포트폴리오 배분, 암호화폐 트레이딩, HFT
  2. Agent Layer: ElegantRL, RLlib, Stable Baselines3
  3. Environment Layer: Gym 기반 환경 [Columbia](https://openfin.engineering.columbia.edu/sites/default/files/content/publications/3490354.3494366.pdf) [github](https://github.com/AI4Finance-Foundation/FinRL)
- **데이터 통합**: Alpaca, Binance, CCXT, Yahoo Finance 등 [github](https://github.com/AI4Finance-Foundation/FinRL)
- **특징**: 앙상블 전략, 분산 학습(FinRL-Podracer), 벤치마크 환경 [Columbia](https://openfin.engineering.columbia.edu/sites/default/files/content/publications/3490354.3494366.pdf)
- **한계**: 주로 연구 중심, 실전 트레이딩 인프라 제한적

### Tier 2: 강력한 기능에 일부 제약

**QuantConnect (LEAN)** (평점 8.5/10)
- 전문가급 멀티에셋 트레이딩 플랫폼 [QuantConnect +2](https://www.lean.io/)
- 완전한 Python ML 스택 지원(PyTorch, TensorFlow, scikit-learn) [QuantConnect](https://www.quantconnect.com/docs/v2/writing-algorithms/key-concepts/algorithm-engine)
- 클라우드 기반 파라미터 최적화, 병렬 백테스팅
- 테라바이트급 클린 데이터 접근
- 제약: 실전 트레이딩 월 $8-40+ 비용, [AlgoTrading101](https://algotrading101.com/learn/quantconnect-guide/) RL 중심성 낮음 [Qmr](https://www.qmr.ai/best-backtesting-library-for-python/)

**TensorTrade** (평점 7.5/10)
- RL 연구/실험용 특화 [GitHub](https://github.com/tensortrade-org/tensortrade)
- 네이티브 TensorFlow 통합, Gym 호환 환경 [GitHub](https://github.com/tensortrade-org/tensortrade)
- 고도로 커스터마이징 가능한 컴포저블 아키텍처 [GitHub](https://github.com/tensortrade-org/tensortrade)
- 제약: 개발 속도 느림, 프로덕션 준비도 낮음 [Qmr](https://www.qmr.ai/best-backtesting-library-for-python/)

### Tier 3: 전통적 프레임워크(외부 ML 필요)

**Jesse** (평점 7/10)
- 빠른 백테스팅, 외부 ML 통합 [GitHub](https://github.com/jesse-ai/jesse) [PyPI](https://pypi.org/project/jesse/)
- Optuna로 전략 파라미터 최적화 [PyPI](https://pypi.org/project/jesse/)
- 네이티브 DL 지원 없음, 외부 학습 필요
- 장점: 빠른 프로토타이핑, 깔끔한 API, 실전 트레이딩 지원 [Jesse](https://jesse.trade/) [Qmr](https://www.qmr.ai/best-backtesting-library-for-python/)

**Backtrader** (평점 6/10): 성숙하고 안정적, ML 지원 없음 [Greyhoundanalytics +4](https://greyhoundanalytics.com/blog/vectorbt-vs-backtrader/)
**Zipline** (평점 5.5/10): Quantopian 레거시, 커뮤니티 유지보수 불확실 [Medium +3](https://medium.com/@trading.dude/battle-tested-backtesters-comparing-vectorbt-zipline-and-backtrader-for-financial-strategy-dee33d33a9e0)

**Gekko**: ⚠️ 2019년 개발 중단, 사용 비권장 [Wizb](https://gekko.wizb.it/) [GitHub](https://github.com/askmike/gekko)

### 권장사항

- **암호화폐 + RL**: Freqtrade
- **주식/멀티에셋 + ML**: QuantConnect
- **RL 연구**: FinRL
- **빠른 전략 테스트**: Jesse

## 파라미터 유의미성 검증

### 통계적 유의성 검증

**순열 검사(Permutation Test)**
- 관찰된 효과가 무작위 확률로 발생 가능한지 테스트 [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)
- 복원 없이 샘플링(데이터 셔플) [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)
- p-value \< 0.05면 통계적으로 유의미
- 용도: "55캔들"이 임의 값보다 유의미하게 나은지 검증

**부트스트랩(Bootstrap)**
- 복원 추출로 신뢰구간 추정 [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)
- 분포 가정 불필요 [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)
- 양적 가설 검증과 신뢰구간에 적합 [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)
- 순열보다 일반적이나 보수성 낮음 [towardsdatascience](https://towardsdatascience.com/bootstrapping-vs-permutation-testing-a30237795970/)

**정보 계수(Information Coefficient)**
- 예측 수익률과 실제 수익률 간 상관관계
- IC = 0.05-0.10이면 "뛰어난" 퀀트 모델
- IC ≈ 0이면 예측력 없음
- 롤링 윈도우로 IC 안정성 추적 [Algotradinglib +2](https://algotradinglib.com/en/pedia/i/information_coefficient_(ic).html)

### Walk-Forward 분석

**골드 스탠다드** 검증 방법:
1. 데이터를 in-sample(학습)과 out-of-sample(검증)로 분할
2. In-sample 데이터로 파라미터 최적화(예: 2010-2015)
3. Out-of-sample 기간 테스트(예: 2016년)
4. 윈도우를 앞으로 이동(2011-2016 학습, 2017 테스트)
5. 모든 out-of-sample 결과 결합 [quantinsti](https://blog.quantinsti.com/walk-forward-optimization-introduction/) [MQL5](https://www.mql5.com/en/blogs/post/756386)

**Walk-Forward Efficiency(WFE)** = Out-of-sample 연간수익률 / In-sample 연간수익률
- WFE \> 50-60%: 전략 수익 가능성 높음
- WFE \< 50%: 과적합 [Unger Academy](https://ungeracademy.com/posts/how-to-use-walk-forward-analysis-you-may-be-doing-it-wrong)

### 몬테카를로 시뮬레이션

**재배열 방법(Reshuffle)**: 과거 거래를 무작위로 1000+회 재정렬, 백테스트가 "운 좋은" 거래 순서인지 확인. 백테스트 드로다운이 종종 몬테카를로 최악 경우의 2-3배 작음. [buildalpha](https://www.buildalpha.com/monte-carlo-simulation/)

**무작위화 방법(Randomized)**: 진입 유지, 청산 무작위화. 여전히 수익이면 진입 로직에 엣지 있음. [buildalpha](https://www.buildalpha.com/monte-carlo-simulation/)

**순열 방법(Permutation)**: 가격 데이터 셔플. 전략이 순열 데이터에서 실패해야 진짜 패턴 활용, 수익이면 노이즈 활용. [buildalpha](https://www.buildalpha.com/monte-carlo-simulation/)

**드로다운 분석**: 1000+ 시뮬레이션으로 95번째 백분위수 드로다운 계산. 이에 맞춰 자본화. 백테스트 10% 드로다운, 몬테카를로 95% 신뢰구간 25% 드로다운이면 25%에 대비해야 함. [buildalpha](https://www.buildalpha.com/monte-carlo-simulation/)

### 다중 가설 검증 보정

100개 파라미터를 α=0.05로 테스트하면 5개 가짜 양성 예상.

**Bonferroni 보정**: α를 테스트 수로 나눔(α = 0.05/100 = 0.0005). 매우 보수적, 가짜 양성 하나도 용납 안 할 때. [Data102 +3](https://data102.org/ds-102-book/content/chapters/01/03_multiple_tests.html)

**Benjamini-Hochberg(FDR)**: 발견된 것 중 가짜 양성 비율 제어. Bonferroni보다 덜 보수적, 통계적 검정력 높음. 대규모 테스트(\>20)에 적합. [Data102 +3](https://data102.org/ds-102-book/content/chapters/01/03_multiple_tests.html)

**신경망 파라미터 적용 워크플로우**:
1. 신경망이 N개 파라미터 조합 제안
2. 각 조합 테스트, N개 p-value 획득
3. 다중 검증 보정 적용
4. 보정된 임계값 통과한 파라미터만 수락

### 백테스팅 함정 회피

**과적합 방지**:
- 파라미터 수 제한
- Out-of-sample 데이터 20-30% 예약
- ±10-20% 파라미터 변동에도 성능 유지되어야(강건성) [QuantInsti +3](https://blog.quantinsti.com/walk-forward-optimization-introduction/)

**전방 편향(Look-ahead bias)** 회피: 시점 데이터베이스 사용, 실행 지연 모델링, 지표가 과거 데이터만 사용하도록

**생존 편향(Survivorship bias)** 회피: 상장폐지 주식 포함(연간 1.6-2.1% 수익률 과대평가 방지), CRSP 같은 생존편향 없는 데이터베이스 사용 [Quantified Strategies](https://www.quantifiedstrategies.com/survivorship-bias-in-backtesting/) [Luxalgo](https://www.luxalgo.com/blog/survivorship-bias-in-backtesting-explained/)

### 파라미터 안정성 테스트

**시장 국면 안정성**: 상승장, 하락장, 횡보장, 고변동성에서 테스트 [RoboForex](https://blog.roboforex.com/blog/2021/02/19/how-to-check-the-stability-of-your-trading-system/)

**최적화 프로파일 분석**: 3D 표면 플롯(X=파라미터1, Y=파라미터2, Z=성능). 강건한 전략은 넓은 파라미터 범위에 걸쳐 높은 플래토. 과적합은 좁은 피크. [TradingTact](https://tradingtact.com/strategy-optimization-profile/)

**정량적 안정성**: 최적 파라미터 주변 ±20% 테스트. 성능 30%\> 하락하면 안정성 낮음, 70%\> 유지하면 안정성 양호.

### 구현 도구

- **VectorBT**: 초고속 벡터화 백테스팅, 1000개 전략을 다른 도구의 1개 테스트 시간에 수행 [VectorBT +5](https://vectorbt.dev/)
- **Backtrader**: 성숙하고 안정적, 이벤트 기반, 내장 최적화 [Greyhoundanalytics +4](https://greyhoundanalytics.com/blog/vectorbt-vs-backtrader/)
- **PyFolio**: 성과 분석, 샤프/소르티노/칼마 비율, 롤링 변동성 [Backtrader](https://www.backtrader.com/docu/analyzers/pyfolio/)
- **AlphaLens**: 팩터 분석, IC 계산, 예측 알파 평가 [Quantopian](https://www.quantopian.com/posts/factor-tear-sheet) [GitHub](https://github.com/PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition_Original/blob/master/04_alpha_factor_research/README.md)

## 앙상블 기법과 리스크 관리

### 모델 앙상블 아키텍처

**스태킹 앙상블**:
- 2계층: Level 0 기본 학습기(CNN, LSTM, Transformer, XGBoost), Level 1 메타 학습기(랜덤 포레스트, XGBoost) [Towards Data Science](https://towardsdatascience.com/a-deep-dive-into-stacking-ensemble-machine-learning-part-ii-69bfc0d6e53d/) [arxiv](https://arxiv.org/html/2410.20253v3)
- 연구 증거: CNN+LSTM+XGBoost 스태킹이 최고 개별 모델 대비 1.5-2.2% 정확도 향상 [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2468227624001066) [arXiv](https://arxiv.org/html/2506.22055v1)
- LSTM+ANN 앙상블은 R²=0.5375(개별 모델 대비 20%+ 향상) [arxiv](https://arxiv.org/html/2410.20253v3)

**CNN-LSTM-Transformer 결합**:
```
입력 → Conv1D layers(패턴 추출) → LSTM layers(시간 종속성) → Dense
입력 → Transformer(attention) → LSTM → Dense
↓
스태킹: 모든 예측을 메타모델 입력으로
↓
최종 예측
```
[Insider Finance](https://wire.insiderfinance.io/time-series-ensemble-trading-with-cnn-lstm-and-tcn-a-case-study-with-66-941-5-returns-66c65c69f9b2) [Medium](https://imbuedeskpicasso.medium.com/66941-5-returns-in-testing-and-900-live-trades-in-action-a-journey-through-time-series-ensemble-7ad4b833ae9f)

**LSTM-Transformer-MLP(LSTM-mTrans-MLP)**: LSTM이 장단기 종속성 식별, 수정된 Transformer가 attention으로 문맥 특징 추출, MLP가 복잡한 비선형 관계 학습. [MDPI](https://www.mdpi.com/2413-4155/7/1/7) 비트코인/이더리움 데이터셋에서 우수 성능. [ADS](https://ui.adsabs.harvard.edu/abs/2024arXiv240303606L/abstract) [arXiv](https://arxiv.org/html/2503.18096v1)

### 다중 파라미터 예측 앙상블

**문제**: 모델들이 서로 다른 최적 파라미터 제안(이동평균 윈도우: 20, 50, 100)

**해결책 1 - 가중 투표**:
```python
def ensemble_parameters(predictions, weights):
    weighted_sum = sum(p * w for p, w in zip(predictions, weights))
    return weighted_sum / sum(weights)

# 예시
ma_windows = [(20, 0.5), (50, 0.3), (100, 0.2)]
optimal_ma = 20*0.5 + 50*0.3 + 100*0.2 = 45
```

**해결책 2 - 다중 전략 포트폴리오**:
각 파라미터 세트로 별도 전략 운영, 성능에 따라 자본 배분(빠른 MA 50%, 중간 MA 30%, 느린 MA 20%)

**해결책 3 - Multi-Armed Bandit**:
각 파라미터 세트를 "arm"으로 취급, Thompson Sampling이나 UCB로 탐험/활용 균형, 실시간 성능 기반 지속 업데이트

**해결책 4 - 동적 파라미터 선택**:
온라인 학습 알고리즘으로 최고 전문가 모델 선택, 최근 성능 기반 지수가중 선택 [Medium](https://medium.com/@sanderink.ursina/continuous-adaptation-in-non-stationary-reinforcement-learning-0860f33e1e73) [ACM Other conferences](https://dl.acm.org/doi/10.1145/3533271.3561780)

### 실시간 리스크 관리

**포지션 사이징**:

1. **고정 비율 리스크**: 거래당 자본의 1-2% 위험 [DailyForex](https://www.dailyforex.com/forex-articles/algorithmic-trading-risk-management/216030)
   - Position Size = (Max Risk per Trade) / (Stop Loss per Share)

2. **변동성 기반**: ATR에 따라 조정
   - Position Size = Capital * Risk% / (ATR * Multiplier)
   - ATR 상승(고변동성) 시 포지션 감소

3. **켈리 기준(Kelly Criterion)**:
   - f* = (bp - q) / b, 여기서 b=배당률, p=승률, q=패율 [Wikipedia +3](https://en.wikipedia.org/wiki/Kelly_criterion)
   - **암호화폐에 중요**: 프랙셔널 켈리(Full Kelly의 0.25-0.5) 사용 [Bsic](https://bsic.it/exploring-the-application-of-kellys-criterion-in-portfolio-optimization/)
   - Full Kelly는 암호화폐의 두꺼운 꼬리 분포에 너무 공격적 [Bsic](https://bsic.it/exploring-the-application-of-kellys-criterion-in-portfolio-optimization/)
   - 연구: 멀티에셋 포트폴리오에서 비트코인 최적 배분 2-3%
   - 베이지안 업데이트로 p와 b를 실시간 조정 [ETC Group](https://etc-group.com/blog/crypto-research/whats-the-optimal-allocation-to-digital-assets/) [Invest with CARL](https://investwithcarl.com/learning-center/investment-basics/dynamic-adaptive-kelly-criterion-bridging-theory-and-practice-for-modern-portfolio-optimization)

4. **리스크 패리티(Risk Parity)**:
   - 변동성의 역수로 자본 배분
   - 각 자산이 포트폴리오에 동일 리스크 기여
   - w_i = (1/σ_i) / Σ(1/σ_j) [Wikipedia](https://en.wikipedia.org/wiki/Risk_parity) [QuantPedia](https://quantpedia.com/risk-parity-asset-allocation/)
   - **계층적 리스크 패리티(HRP)**: 그래프 이론과 ML 사용, 트리 클러스터링 → 유사 디양화 → 재귀 이분할 [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S154461232030177X) [Phemex](https://phemex.com/academy/how-to-use-risk-parity-in-crypto-trading)

**스탑로스 전략**:

- **ATR 기반 스탑**: Stop = Entry Price ± (ATR * 2-3), 변동성에 동적 조정 [Nurp](https://nurp.com/wisdom/risk-management-systems-in-algorithmic-trading-a-comprehensive-framework/)
- **트레일링 스탑**: 가격 추종하며 이익 확정, 상승여력 허용
- **시간 기반 스탑**: 기한 내 성과 없으면 청산, 자본 묶임 방지 [Tradetron](https://tradetron.tech/blog/the-importance-of-risk-management-in-algo-trading) [Tradetron](https://tradetron.tech/blog/enhancing-risk-management-in-algo-trading-techniques-and-best-practices-with-tradetron/)

**드로다운 제한 및 변동성 조정**:

```python
# 변동성 체제 기반 동적 포지션 사이징
def adjust_position_size(base_size, current_vol, baseline_vol):
    vol_ratio = baseline_vol / current_vol
    adjusted_size = base_size * min(vol_ratio, 2.0)  # 2배 상한
    return adjusted_size

# 고변동성 시 레버리지 감소
if crypto_volatility > historical_avg * 1.5:
    reduce_position_sizes(factor=0.5)
    tighten_stops(factor=0.75)
```

**위기 프로토콜**:
- 일일 손실 한도: 일 드로다운 3.5-5% 초과 시 거래 중단
- 전체 드로다운 상한: 15-20%에서 시스템 완전 중단
- 연속 손실 카운터: 연속 3-5회 손실 후 일시정지
- 킬 스위치: 극단적 시장 조건
- 서킷 브레이커: 급격한 가격 변동(1분 5%\> 이동)

### 포트폴리오 최적화

**멀티에셋 켈리**: 로그(포트폴리오 부) 최대화, 암호화폐 간 상관관계 고려, 공분산 행렬 추정 필요. [arXiv](https://arxiv.org/pdf/1710.00431)

**계층적 리스크 패리티(HRP)**:
- 전통적 리스크 기반 전략 능가
- 더 나은 테일 리스크 관리와 분산 속성
- 비트코인 최적 배분 2-6%
- 최소 분산 및 최대 샤프 포트폴리오보다 우수 [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S154461232030177X)

## 암호화폐 특화 특징 공학

### 기술적 지표

**필수 지표**:
- **추세**: SMA, EMA, MACD, ADX, 볼린저 밴드
- **모멘텀**: RSI(14, 30, 200), 스토캐스틱(%K, %D), ROC
- **변동성**: ATR, 볼린저 [Technical Analysis Library in Python](https://technical-analysis-library-in-python.readthedocs.io/en/latest/ta.html) 밴드 폭, 켈트너 채널
- **거래량**: OBV, 거래량 가중 지표, CMF

**주요 라이브러리**:

1. **TA-Lib**: 150+ 지표, C 라이브러리(2-4배 빠름), 산업 표준
2. **pandas-ta**: 141 지표 + 62 TA-Lib 패턴(총 203개), 순수 Python, 전략 시스템
3. **ta**: 시계열용 Python 라이브러리, 모멘텀/추세/변동성/거래량 범주

**특징 선택 연구**: 카이제곱 테스트로 중요도 평가. 핵심 지표: RSI30, MACD, MOM30, %K200, %K30, RSI14, CCI20. 다중 지표 결합이 예측 향상.

### 호가창 특징

**Level 1(최우선호가)**:
- 호가 스프레드
- 매수-매도 불균형: (매수량 - 매도량) / (매수량 + 매도량)
- 마이크로프라이스: (매수가 * 매도량 + 매도가 * 매수량) / (매수량 + 매도량)

**Level 2(호가잔량)**:
- 호가잔량 깊이(가격 수준별 누적 거래량)
- 다중 레벨 가중 중간가
- 호가창 압력: 깊이 내 순 매수/매도 거래량

**Level 3(전체 호가창)**:
- 주문 흐름 불균형
- 대형 주문 감지
- 마켓 메이커 존재 지표

### 감성 분석

**데이터 소스**: 트위터/X 감성, 레딧 감성(r/cryptocurrency), 뉴스 감성(CoinTelegraph, CoinDesk), 공포탐욕지수

**NLP 기법**: 사전학습 모델(FinBERT, CryptoBERT), 감성 점수(긍정/부정/중립), 언급량으로 관심도 측정

**연구 발견**: 뉴스 감성이 암호화폐 예측 향상, 소셜 미디어 감성이 비트코인에 예측력, LLM 기반 감성 분석 점점 효과적

### 온체인 지표

**필수 지표**:
- **네트워크 활동**: 일일 활성 주소, 거래 건수, 거래량
- **채굴**: 해시레이트, 채굴자 수익, 난이도 조정
- **보유자 행동**: 거래소 입출금, HODL waves, 코인 에이지
- **밸류에이션**: NVT 비율(Network Value to Transactions), MVRV(Market Value to Realized Value)
- **공급 지표**: 거래소 공급량, 1년 이상 미이동 공급량

**예측력**: 비트코인 공급의 원가 기준이 지지/저항 식별, 거래소 유입이 매도 압력 예측, 활성 주소가 가격 이동과 상관관계, 온체인 데이터가 축적/분산 국면 신호.

**데이터 소스**: Glassnode, Santiment, IntoTheBlock, 블록체인 탐색기(Etherscan, Blockchain.com)

### 암호화폐 특수 특징

**펀딩 비율(Funding Rates)**:
- 무기한 선물 펀딩: 롱/숏 간 8시간마다 교환되는 수수료
- 양수 펀딩: 롱이 숏에게 지불(강세 감성)
- 음수 펀딩: 숏이 롱에게 지불(약세 감성)
- 극단적 펀딩 비율은 반전 신호 가능
- 거래소별 추적(바이낸스, 바이비트, OKX)
- 활용: 높은 음수 펀딩 + 가격 바닥 → 잠재적 롱 스퀴즈

**청산 데이터(Liquidation Data)**:
- 마진 부족 시 레버리지 포지션 강제 청산
- **청산 캐스케이드**: 대규모 청산이 가격 이동 유발
- **청산 히트맵**: 과도한 레버리지 포지션 위치 시각화
- **데이터 소스**: CoinGlass, CoinAnk, Gate.com 청산 API
- **매매 전략**: 최대 고통(max-pain) 수준 식별, 숏 스퀴즈 예측
- **핵심 지표**: 1시간/24시간 청산량(롱 vs 숏), 특정 가격 청산 클러스터

**미결제약정(Open Interest)**:
- 미결제 계약의 총 명목 가치
- 상승 OI + 상승 가격 → 레버리지 롱 증가
- 상승 OI + 하락 가격 → 레버리지 숏 증가
- 하락 OI → 포지션 청산

**거래소 특수 패턴**: 베이시스(선물-현물 차이), 펀딩 비율 차익거래, 거래소별 유동성 패턴

### 전처리 기법

**정규화 방법**:

1. **Min-Max Scaling**: [0, 1] 범위로 매핑, 이상치에 민감
2. **Z-Score**: 평균 0, 분산 1, 정규분포 데이터에 적합
3. **Robust Scaling**: 중앙값과 IQR 사용, **이상치에 극도로 강건, 암호화폐 권장**
4. **로그 수익률**: 금융 표준, 정상성, 더 나은 분포 속성

**디트렌딩**:
- **선형 디트렌딩**: 최적합선 제거
- **1차 차분**: 연속 관측 간 차이, 추세 제거 및 정상성 달성
- **HP 필터**: 비결정적 장기 성분 추출
- **EMD**: 적응형 분해(IMF)

**변동성 군집 처리**:

**GARCH 모델**: 시간 변동 변동성 모델링, "큰 변화는 큰 변화를 따른다" 포착

**암호화폐용 주요 변종**:
- **IGARCH**: 고도로 지속적인 변동성(무한 기억)
- **GJRGARCH**: 비대칭 변동성(레버리지 효과)
- **TARCH**: 비대칭 충격용 임계값 ARCH

```python
from arch import arch_model
model = arch_model(returns, vol='Garch', p=1, q=1)
fitted = model.fit()
conditional_vol = fitted.forecast(horizon=1).variance
```

**ML용 전처리**: 조건부 변동성을 특징으로 추출, 변동성 체제를 범주형 특징으로, 롤링 변동성으로 정규화, 변동성 조정 수익률 = 수익률 / 변동성

## 온라인 학습과 모델 업데이트

### 비정상 시장의 도전

**암호화폐 시장 특성**:
- 비정상 분포(평균/분산이 시간에 따라 변함)
- 체제 전환(상승장/하락장, 고변동성/저변동성)
- 24/7 거래, 시장 휴장 없음
- 갑작스런 충격 취약(규제, 해킹, 거시경제 이벤트)

**정적 모델의 문제**: 과거 데이터로 최적화된 파라미터가 낡음, 시장 구조 진화, 개념 표류(특징-타겟 관계 변화), 재학습 없이 성능 저하

### 온라인 학습 전략

**전문가 앙상블과 온라인 선택**:
- 오프라인에서 다양한 앙상블 학습(다른 체제/전략)
- 온라인 학습 알고리즘으로 실시간 전문가 선택/혼합
- 최근 성능 기반 지수가중 선택
- 예: Optimistic Adapt ML-Prod(OAMP) 알고리즘
- 전체 재학습 없이 체제 변화 적응

**증분 학습(Incremental Learning)**:
- 새 관측마다 모델 파라미터 업데이트
- 스트리밍 데이터로 확률적 경사하강법
- 최근 데이터 슬라이딩 윈도우 유지
- 무관한 패턴의 "기억" 방지 위해 오래된 데이터 폐기

**메타러닝(Learning to Learn)**:
- 다양한 시장 시나리오 학습(상승장, 하락장, 고변동성, 저변동성)
- 적은 그래디언트 스텝으로 빠른 적응
- RL용 MAML(Model-Agnostic Meta-Learning)
- 새 시장 체제용 Few-shot 학습

**적응형 리밸런싱**:
```python
# 개념 표류 감지
from scipy import stats
def detect_drift(recent_errors, baseline_errors):
    _, p_value = stats.ks_2samp(recent_errors, baseline_errors)
    return p_value < 0.05  # 유의미한 분포 변화

# 적응형 재학습
def adaptive_retrain(model, performance_history, threshold=0.05):
    recent_perf = performance_history[-30:]  # 최근 30일
    if recent_perf.mean() < threshold:
        model.fit(recent_data)  # 성능 저하, 재학습
    return model
```

**동적 후회 최소화**: 최고 동적 전환 정책 대비 후회 최소화, 2계층 온라인 앙상블(다중 기본 학습기 + 메타 알고리즘), 실시간 최고 성능자 추적, 이론적 보장: O(√T) 후회 한계

**시간 변동 포트폴리오 최적화**: EWMA로 공분산 행렬 업데이트, 최근 변동성 기반 적응형 리스크 타겟팅, 시장 조건 기반 리밸런싱 빈도(고변동성 시 일일, 안정 시 주간)

### 실용 구현 프레임워크

**다층 접근**:
1. **Layer 1**: 전문 전문가(추세 추종자, 평균 회귀, 모멘텀)
2. **Layer 2**: 온라인 메타 학습기가 전문가 선택
3. **Layer 3**: 리스크 관리 오버레이

**롤링 윈도우 전략**:
- 학습 윈도우: 2년 데이터
- 검증 윈도우: 3-6개월
- 테스트/배포: 1개월
- 재학습 빈도: 주간 또는 표류 감지 시

**특징 중요도 모니터링**: 시간 경과에 따른 특징 중요도 추적, 예측력 상실 특징 제거, 새 패턴 포착 특징 추가, 설명가능성용 SHAP 값

**A/B 테스팅**: 다중 모델 버전 병렬 실행, 최근 성능 기반 자본 배분, 더 나은 성능 모델로 점진적 전환, 보수적 기준 전략 유지

## 추천 시스템 아키텍처

### 전체 시스템 설계

**기본 층(특화 모델)**:
1. **추세 모델**: Transformer + LSTM으로 추세 감지
2. **평균 회귀 모델**: 패턴 인식용 CNN
3. **변동성 모델**: 변동성 예측용 GARCH + LSTM
4. **감성 모델**: 뉴스/소셜 감성용 FinBERT

**특징 공학 층**:
- 기술적 지표(TA-Lib/pandas-ta)
- 호가창 특징
- 온체인 지표
- 펀딩 비율 \u0026 청산 데이터

**메타 층(스태킹)**:
```python
class CryptoEnsemble:
    def __init__(self):
        self.base_models = {
            'lstm': LSTMModel(units=128, layers=3),
            'cnn': CNNModel(filters=64, kernel_size=5),
            'transformer': TransformerModel(heads=8, depth=4),
            'xgboost': XGBRegressor(n_estimators=100)
        }
        self.meta_model = RandomForestRegressor(n_estimators=50)
        self.risk_manager = RiskManager()
    
    def train(self, X, y):
        # 기본 모델 학습
        predictions = []
        for model in self.base_models.values():
            model.fit(X, y)
            predictions.append(model.predict(X_val))
        
        # 기본 예측으로 메타 모델 학습
        X_meta = np.column_stack(predictions)
        self.meta_model.fit(X_meta, y_val)
    
    def predict(self, X):
        # 기본 예측 획득
        base_preds = [m.predict(X) for m in self.base_models.values()]
        X_meta = np.column_stack(base_preds)
        
        # 메타 예측
        signal = self.meta_model.predict(X_meta)
        
        # 리스크 관리 적용
        position = self.risk_manager.size_position(signal)
        return position
```

**리스크 관리 층**:
- 켈리 기반 포지션 사이징
- ATR 기반 스탑로스
- 드로다운 모니터링
- 변동성 조정 레버리지

### 구현 로드맵

**Phase 1 - 기초(1-4주)**:
1. 데이터 파이프라인 구축(OHLCV, 호가창, 온체인, 감성)
2. 기술적 지표 구현(pandas-ta/TA-Lib)
3. 기본 전처리(정규화, 디트렌딩)
4. 리스크 관리 모듈(포지션 사이징, 스탑)

**Phase 2 - 모델 개발(5-12주)**:
1. 개별 기본 모델 학습(LSTM, CNN, Transformer, XGBoost)
2. 스태킹 앙상블 구현
3. 과거 데이터 백테스팅(최소 2년)
4. 하이퍼파라미터 최적화

**Phase 3 - 고급 특징(13-16주)**:
1. 암호화폐 특수 특징 통합(펀딩, 청산, 온체인)
2. 온라인 학습 프레임워크 구현
3. 체제 감지 추가
4. 파라미터 앙상블 로직 개발

**Phase 4 - 프로덕션(17-20주)**:
1. 실시간 데이터로 모의 거래
2. 표류 및 성능 저하 모니터링
3. 자동 재학습 파이프라인 구현
4. A/B 테스트 모델 버전
5. 보수적 포지션 크기로 실거래 확대

## 재해적 손실 방지 규칙

**최대 한도**:
- 자산당 포트폴리오의 10% 최대 포지션
- 최대 레버리지 2배, 일반적으로 1배
- 일일 손실 한도: 계좌 가치의 3.5%
- 최대 드로다운: 15-20%에서 시스템 완전 중단
- 상관관계 한도: 고상관 자산에 최대 30% 배분

**거래 전 검사**:
```python
def pre_trade_validation(trade, portfolio):
    checks = {
        'position_size': trade.size <= portfolio.value * 0.10,
        'leverage': portfolio.leverage <= 2.0,
        'daily_loss': portfolio.daily_pnl > -portfolio.value * 0.035,
        'correlation': check_correlation_limits(trade, portfolio),
        'liquidity': trade.volume <= market_volume * 0.01
    }
    return all(checks.values())
```

**서킷 브레이커**:
- 연속 3회 손실 후 거래 일시정지
- 거래소 다운타임/연결 문제 시 중단
- 극단적 변동성(1분 5%\> 이동) 시 정지
- 최대 드로다운 임박 시 모든 포지션 비상 청산

**모니터링 대시보드 지표**:
- 실시간 P\u0026L(일간, 주간, 월간)
- 피크 대비 현재 드로다운
- 샤프 비율(30/90일 롤링)
- 승률과 이익 팩터
- 포지션 집중도
- VAR(Value at Risk) 추정
- 레버리지 포지션 청산 거리

## 핵심 성공 요인

**강건한 백테스팅**: Walk-forward 검증, out-of-sample 테스트, 몬테카를로 시뮬레이션, 다중 가설 검증 보정

**리스크 우선 접근**: 이익 극대화보다 자본 보존. 실전 드로다운은 백테스트의 2-3배 가정.

**적응형 시스템**: 비정상 시장용 온라인 학습, 개념 표류 감지, 자동 재학습 파이프라인

**다각화**: 다중 전략, 시간대, 자산. 단일 전략이나 파라미터에 의존하지 않음.

**지속 모니터링**: 이상 징후 자동 경보, IC 추적, 몬테카를로 에쿼티 밴드 대비 성능 모니터링

**점진적 배포**: 작게 시작, 점진적 확대. 보수적 포지션 크기로 모의 거래 후 실거래.

## 최신 연구 하이라이트(2024-2025)

**Helformer 모델**: MAPE 0.0148%, 샤프 비율 18.06, 925% 수익률(매수-보유 277% 대비), 15개 암호화폐에 재학습 없이 전이학습

**Conv-LSTM**: 2024년 리뷰에서 비트코인, 도지코인, 이더리움, 라이트코인 전반 최고 예측 정확도

**Enhanced CNN-LSTM with VAE**: R²=0.99, MAE=0.008, SHAP 해석가능성

**DDQN for RSI 최적화**: 베이지안 최적화보다 우수, 5.83배 빠른 실행, 샤프 비율 보상 함수로 최고 Q-학습 시스템

**Pyraformer**: 정확도와 속도에서 우수한 균형, DRL과 통합

**LSTM vs 기술적 분석**: LSTM이 1년 미만 65.23% 누적 수익률, 전통적 기술적 분석(EMA, MACD+ADX) 능가

## 결론

신경망이 차트 데이터로부터 트레이딩 파라미터를 직접 학습하는 시스템은 더 이상 이론이 아닌 현실입니다. 핵심은 **올바른 아키텍처 선택**(하이브리드 CNN-LSTM-Transformer), **강력한 검증**(Walk-forward, 몬테카를로, 다중 검증 보정), **엄격한 리스크 관리**(켈리 기준, ATR 스탑, 드로다운 한도), **적응형 학습**(온라인 학습, 메타러닝, 개념 표류 감지)의 결합입니다.

**프로덕션 암호화폐 트레이딩**에는 **Freqtrade + FreqAI**가 최적입니다(PyTorch 통합, RL/지도학습, 실전 검증됨). **RL 연구**에는 **FinRL**(최첨단 알고리즘, 앙상블 방법). **빠른 프로토타이핑**에는 **Jesse**(깔끔한 API, Optuna 통합).

파라미터가 유의미한지 판단하려면: 순열 검사 p\<0.05, Walk-forward 효율성 \>50%, IC \>0.03, ±20% 파라미터 변동에 70%\> 성능 유지, 다중 시장 체제에서 작동, 몬테카를로 무작위화 통과가 필수입니다.

최종적으로, **자동화된 파라미터 학습 시스템 구축**은 가능하며 효과적이지만, 통계적 검증, 리스크 관리, 지속적인 모니터링 없이는 재앙적 손실로 이어질 수 있습니다. "55캔들"이나 "1.4배" 같은 파라미터가 진짜 엣지인지 아니면 노이즈 피팅인지 구별하는 것이 장기 성공의 열쇠입니다.


다음은 연구 2 입니다
계층적 적응형 코인 거래 시스템 (HATS) 설계 보고서: 신경망 기반 매개변수 최적화 및 전략 실행 아키텍처 ​I. 서론 및 프로젝트 범위 정의 ​본 보고서는 사용자가 수립한 정적인 기술적 분석(Technical Analysis, TA) 기반의 거래 규칙(예: 55캔들 거래량 평균의 1.4배, 9캔들 이동평균)을 인공지능 기반의 동적이고 적응적인 시스템으로 전환하기 위한 전문적인 아키텍처 설계안을 제시한다. 기존의 방식은 매개변수(P: 55캔들, 1.4배, 9캔들)를 차트 분석을 통해 수동으로 결정하고, 이를 바탕으로 매수/매도 결론을 도출하는 방식이었다. ​본 설계의 핵심 목표는 두 가지 단계의 의사결정을 모두 신경망이 수행하도록 하는 것이다: 첫째, 최적의 전략 매개변수(P^*)를 자동으로 도출하고 해당 매개변수의 금융적 유의미성(Significance)을 검증하는 단계; 둘째, 최적화된 $P^*$를 바탕으로 실제 고빈도 거래 신호(Execution)를 생성하는 단계이다. 이러한 복합적 요구사항을 충족하기 위해, 시간 종속적 데이터 분석에 강점을 가지는 하이브리드 심층 학습 모델(CNN, LSTM, Transformer)과 전략적 의사결정 및 최적화에 탁월한 강화 학습(Reinforcement Learning, RL)을 통합한 **계층적 적응형 거래 시스템 (Hierarchical Adaptive Trading System, HATS)**을 제안한다. ​II. 아키텍처 청사진: 계층적 강화 학습 (HRL) 기반 HATS ​사용자가 요구하는 '매개변수 설정'과 '종합적 결론을 통한 매수/매도 결정'의 분리된 단계적 시나리오를 효과적으로 구현하기 위해서는, 서로 다른 시간 스케일과 목적을 갖는 의사결정 문제를 통합적으로 해결할 수 있는 아키텍처가 필수적이다. 이러한 구조적 요구사항은 복잡한 작업을 시간적 추상화(Temporal Abstraction)를 통해 하위 목표로 분해하는 계층적 강화 학습(Hierarchical Reinforcement Learning, HRL) 프레임워크를 통해 가장 효과적으로 달성될 수 있다.  ​HATS는 저빈도(Low-Frequency), 전략적 결정을 담당하는 **메타 정책 계층(Meta-Policy Layer)**과 고빈도(High-Frequency), 전술적 실행을 담당하는 **실행 정책 계층(Execution Policy Layer)**의 2계층 구조로 구성된다. ​이러한 HRL 구조의 채택은 RL 에이전트가 고빈도 거래 환경에서 겪는 긴 궤적(long trajectory) 문제와 수렴 어려움을 해소하는 데 도움을 준다. 메타 정책은 장기적인 위험 조정 수익 극대화를 목표로 매개변수를 설정하고, 실행 정책은 설정된 매개변수를 활용하여 단기적인 수익 극대화(P&L)를 목표로 한다.  ​표 1은 제안된 HRL 아키텍처의 주요 구성 요소와 기능을 요약하여 보여준다. ​표 1: 제안된 2계층 HRL 아키텍처 흐름 (HATS)



이 두가지 연구를 합쳐서 하나의.완선된 프로젝트를 제안해주세요