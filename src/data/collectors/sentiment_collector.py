"""
Sentiment Data Collector
Collects sentiment data from social media and news sources
"""

import requests
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import re


class SentimentCollector:
    """Collects sentiment data from various sources"""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize sentiment collector

        Args:
            config: Configuration with API keys
                - twitter_bearer_token
                - reddit_client_id
                - reddit_client_secret
        """
        self.config = config or {}

    def get_crypto_news_sentiment(
        self,
        keywords: List[str] = None,
        hours: int = 24
    ) -> Dict:
        """
        Get sentiment from crypto news (using free NewsAPI)

        Args:
            keywords: Keywords to search for
            hours: Number of hours to look back

        Returns:
            Dictionary with sentiment scores
        """
        if keywords is None:
            keywords = ['bitcoin', 'cryptocurrency', 'crypto']

        # This is a placeholder implementation
        # In production, you would use NewsAPI or similar service

        return {
            'timestamp': datetime.now(),
            'positive_count': 0,
            'negative_count': 0,
            'neutral_count': 0,
            'sentiment_score': 0.0,  # -1 to 1
            'volume': 0
        }

    def get_twitter_sentiment(
        self,
        query: str = 'bitcoin',
        hours: int = 24
    ) -> Dict:
        """
        Get sentiment from Twitter/X

        Args:
            query: Search query
            hours: Hours to look back

        Returns:
            Dictionary with sentiment scores
        """
        bearer_token = self.config.get('twitter_bearer_token')

        if not bearer_token:
            print("Warning: Twitter bearer token not provided")
            return self._empty_sentiment()

        # Twitter API v2 endpoint
        url = "https://api.twitter.com/2/tweets/search/recent"

        # Calculate start time
        start_time = datetime.utcnow() - timedelta(hours=hours)
        start_time_str = start_time.strftime('%Y-%m-%dT%H:%M:%SZ')

        params = {
            'query': query,
            'start_time': start_time_str,
            'max_results': 100,
            'tweet.fields': 'created_at,public_metrics'
        }

        headers = {
            'Authorization': f'Bearer {bearer_token}'
        }

        try:
            response = requests.get(url, params=params, headers=headers)
            response.raise_for_status()

            data = response.json()
            tweets = data.get('data', [])

            # Simple sentiment analysis (placeholder)
            # In production, use a proper sentiment model
            sentiment_score = self._analyze_texts([t['text'] for t in tweets])

            return {
                'timestamp': datetime.now(),
                'source': 'twitter',
                'query': query,
                'tweet_count': len(tweets),
                'sentiment_score': sentiment_score,
            }

        except Exception as e:
            print(f"Error fetching Twitter data: {e}")
            return self._empty_sentiment()

    def get_reddit_sentiment(
        self,
        subreddit: str = 'cryptocurrency',
        limit: int = 100
    ) -> Dict:
        """
        Get sentiment from Reddit

        Args:
            subreddit: Subreddit name
            limit: Number of posts to analyze

        Returns:
            Dictionary with sentiment scores
        """
        # Reddit API requires authentication
        # This is a placeholder implementation

        return self._empty_sentiment()

    def _analyze_texts(self, texts: List[str]) -> float:
        """
        Simple sentiment analysis on texts
        In production, use transformers library with FinBERT or similar

        Args:
            texts: List of texts to analyze

        Returns:
            Sentiment score from -1 (negative) to 1 (positive)
        """
        if not texts:
            return 0.0

        # Simple keyword-based sentiment (placeholder)
        positive_words = [
            'bullish', 'moon', 'pump', 'rally', 'gain', 'profit',
            'buy', 'long', 'green', 'up', 'rocket', 'lambo'
        ]
        negative_words = [
            'bearish', 'dump', 'crash', 'loss', 'sell', 'short',
            'red', 'down', 'scam', 'fud', 'fear'
        ]

        total_score = 0
        for text in texts:
            text_lower = text.lower()

            # Count positive and negative words
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)

            if pos_count + neg_count > 0:
                score = (pos_count - neg_count) / (pos_count + neg_count)
                total_score += score

        # Average sentiment
        avg_sentiment = total_score / len(texts) if texts else 0.0
        return max(-1.0, min(1.0, avg_sentiment))

    def get_social_volume(
        self,
        keywords: List[str] = None,
        hours: int = 24
    ) -> Dict:
        """
        Get social media mention volume

        Args:
            keywords: Keywords to track
            hours: Hours to look back

        Returns:
            Dictionary with volume metrics
        """
        if keywords is None:
            keywords = ['bitcoin', 'btc']

        # Placeholder implementation
        # In production, use LunarCrush API or similar

        return {
            'timestamp': datetime.now(),
            'keywords': keywords,
            'total_mentions': 0,
            'sentiment_score': 0.0,
            'engagement': 0,
        }

    def extract_sentiment_features(
        self,
        asset: str = 'BTC',
        hours: int = 24
    ) -> Dict:
        """
        Extract all sentiment features

        Args:
            asset: Asset to analyze
            hours: Hours to look back

        Returns:
            Dictionary of sentiment features
        """
        features = {
            'timestamp': datetime.now(),
            'asset': asset,
        }

        # Map asset to search terms
        search_terms = {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'BNB': 'binance coin'
        }
        query = search_terms.get(asset, asset.lower())

        # Get sentiment from various sources
        news_sentiment = self.get_crypto_news_sentiment([query], hours)
        twitter_sentiment = self.get_twitter_sentiment(query, hours)
        social_volume = self.get_social_volume([query], hours)

        # Combine features
        features.update({
            'news_sentiment': news_sentiment.get('sentiment_score', 0.0),
            'twitter_sentiment': twitter_sentiment.get('sentiment_score', 0.0),
            'twitter_volume': twitter_sentiment.get('tweet_count', 0),
            'social_mentions': social_volume.get('total_mentions', 0),
        })

        # Calculate composite sentiment
        sentiments = [
            news_sentiment.get('sentiment_score', 0.0),
            twitter_sentiment.get('sentiment_score', 0.0),
        ]
        sentiments = [s for s in sentiments if s != 0.0]

        if sentiments:
            features['composite_sentiment'] = sum(sentiments) / len(sentiments)
        else:
            features['composite_sentiment'] = 0.0

        return features

    def _empty_sentiment(self) -> Dict:
        """Return empty sentiment dictionary"""
        return {
            'timestamp': datetime.now(),
            'sentiment_score': 0.0,
            'volume': 0
        }

    def analyze_with_finbert(self, texts: List[str]) -> float:
        """
        Analyze sentiment using FinBERT (financial sentiment model)
        Requires transformers library

        Args:
            texts: Texts to analyze

        Returns:
            Sentiment score
        """
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch

            # Load FinBERT
            tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

            scores = []
            for text in texts[:10]:  # Limit to avoid excessive processing
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

                with torch.no_grad():
                    outputs = model(**inputs)
                    predictions = torch.softmax(outputs.logits, dim=1)

                # Get sentiment (0: negative, 1: neutral, 2: positive)
                sentiment_idx = predictions.argmax().item()
                sentiment_map = {0: -1.0, 1: 0.0, 2: 1.0}
                scores.append(sentiment_map[sentiment_idx])

            return sum(scores) / len(scores) if scores else 0.0

        except ImportError:
            print("transformers library not installed. Using simple sentiment analysis.")
            return self._analyze_texts(texts)
        except Exception as e:
            print(f"Error in FinBERT analysis: {e}")
            return self._analyze_texts(texts)


if __name__ == "__main__":
    # Example usage
    collector = SentimentCollector()

    # Extract sentiment features
    features = collector.extract_sentiment_features('BTC', hours=24)

    print("Sentiment Features:")
    for key, value in features.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # Note: For full functionality, provide API keys in config
    # config = {
    #     'twitter_bearer_token': 'your_token',
    #     'reddit_client_id': 'your_id',
    #     'reddit_client_secret': 'your_secret'
    # }
    # collector = SentimentCollector(config)
