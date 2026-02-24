#!/usr/bin/env python3
"""
Options Pricing + Greeks + Market News Sentiment using Finnhub API

Features:
- Fetch stock price from Finnhub
- Fetch historical candles
- Estimate volatility
- Fetch options chain
- Black-Scholes pricing + Greeks
- Fetch latest market news
- Sentiment scoring of news
"""

import requests
import pandas as pd
import numpy as np
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from scipy.stats import norm
import logging
import sys

# ============================================================
# CONFIG
# ============================================================

FINNHUB_API_KEY = "cv91qm1r01qjq6263psgcv91qm1r01qjq6263pt0"
BASE_URL = "https://finnhub.io/api/v1"

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

LOGGER = logging.getLogger()

# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class OptionContract:
    strike: float
    option_type: str
    expiry: datetime
    underlying_price: float
    implied_vol: float
    days_to_expiry: int


@dataclass
class PricingResult:
    price: float
    delta: float
    gamma: float
    theta: float


# ============================================================
# FINNHUB CLIENT
# ============================================================

class FinnhubClient:

    def __init__(self, api_key: str):
        self.api_key = api_key

    # ----------------------------------------
    # STOCK PRICE
    # ----------------------------------------

    def get_stock_price(self, symbol: str) -> float:

        url = f"{BASE_URL}/quote"

        params = {
            "symbol": symbol,
            "token": self.api_key
        }

        r = requests.get(url, params=params)
        r.raise_for_status()

        data = r.json()

        return float(data["c"])

    # ----------------------------------------
    # HISTORICAL DATA
    # ----------------------------------------

    def get_stock_candles(self, symbol: str, days: int = 365):

        end = int(datetime.now().timestamp())
        start = int((datetime.now() - timedelta(days=days)).timestamp())

        url = f"{BASE_URL}/stock/candle"

        params = {
            "symbol": symbol,
            "resolution": "D",
            "from": start,
            "to": end,
            "token": self.api_key
        }

        r = requests.get(url, params=params)
        r.raise_for_status()

        data = r.json()

        df = pd.DataFrame({
            "Close": data["c"],
            "Time": pd.to_datetime(data["t"], unit="s")
        })

        df.set_index("Time", inplace=True)

        return df

    # ----------------------------------------
    # OPTIONS CHAIN
    # ----------------------------------------

    def get_options_chain(self, symbol: str):

        url = f"{BASE_URL}/stock/option-chain"

        params = {
            "symbol": symbol,
            "token": self.api_key
        }

        r = requests.get(url, params=params)
        r.raise_for_status()

        return r.json()

    # ----------------------------------------
    # NEWS
    # ----------------------------------------

    def get_market_news(self):

        url = f"{BASE_URL}/news"

        params = {
            "category": "general",
            "token": self.api_key
        }

        r = requests.get(url, params=params)
        r.raise_for_status()

        return r.json()


# ============================================================
# VOLATILITY
# ============================================================

def estimate_volatility(df: pd.DataFrame):

    returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()

    vol = returns.std() * math.sqrt(252)

    return vol


# ============================================================
# BLACK SCHOLES
# ============================================================

class BlackScholes:

    def __init__(self, r):
        self.r = r

    def d1_d2(self, S, K, T, sigma):

        d1 = (
            math.log(S / K)
            + (self.r + sigma**2 / 2) * T
        ) / (sigma * math.sqrt(T))

        d2 = d1 - sigma * math.sqrt(T)

        return d1, d2

    def price(self, S, K, T, sigma, option_type):

        d1, d2 = self.d1_d2(S, K, T, sigma)

        if option_type == "call":

            price = S * norm.cdf(d1) - K * math.exp(-self.r*T)*norm.cdf(d2)

            delta = norm.cdf(d1)

        else:

            price = K*math.exp(-self.r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

            delta = norm.cdf(d1)-1

        gamma = norm.pdf(d1)/(S*sigma*math.sqrt(T))

        theta = -(S*norm.pdf(d1)*sigma)/(2*math.sqrt(T))

        return PricingResult(price, delta, gamma, theta)


# ============================================================
# NEWS SENTIMENT
# ============================================================

POSITIVE_WORDS = {
    "gain","surge","up","growth","profit","beat",
    "strong","positive","bullish","rise"
}

NEGATIVE_WORDS = {
    "loss","drop","fall","weak","negative",
    "bearish","decline","down"
}


def score_sentiment(text):

    text = text.lower()

    score = 0

    for word in POSITIVE_WORDS:
        if word in text:
            score += 1

    for word in NEGATIVE_WORDS:
        if word in text:
            score -= 1

    return score


def summarize_news(news):

    scores = []

    for article in news[:20]:

        score = score_sentiment(article["headline"])

        scores.append(score)

    avg = np.mean(scores)

    if avg > 0.5:
        sentiment = "Bullish"
    elif avg < -0.5:
        sentiment = "Bearish"
    else:
        sentiment = "Neutral"

    return sentiment, avg


# ============================================================
# MAIN
# ============================================================

def main():

    symbol = input("Enter ticker: ").upper()

    risk_free = float(input("Risk free rate (0.04): ") or 0.04)

    client = FinnhubClient(FINNHUB_API_KEY)

    LOGGER.info("Fetching stock price...")
    S = client.get_stock_price(symbol)

    LOGGER.info("Price: %s", S)

    LOGGER.info("Fetching historical data...")
    df = client.get_stock_candles(symbol)

    vol = estimate_volatility(df)

    LOGGER.info("Volatility: %.4f", vol)

    LOGGER.info("Fetching news...")
    news = client.get_market_news()

    sentiment, score = summarize_news(news)

    LOGGER.info("Market Sentiment: %s (%.2f)", sentiment, score)

    expiry_days = 30

    K = S

    T = expiry_days/365

    bs = BlackScholes(risk_free)

    result = bs.price(S,K,T,vol,"call")

    print("\n=== Black Scholes ===")

    print("Price:", result.price)

    print("Delta:", result.delta)

    print("Gamma:", result.gamma)

    print("Theta:", result.theta)

    print("\n=== Market Sentiment ===")

    print("Sentiment:", sentiment)

    print("Score:", score)


if __name__ == "__main__":
    main()