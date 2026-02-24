import finnhub
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# CONFIG
# -------------------------------
FINNHUB_API_KEY = "cv91qm1r01qjq6263psgcv91qm1r01qjq6263pt0"
STOCK_TICKERS = ["AAPL","MSFT","TSLA","AMZN","GOOGL"]
POSITIVE_WORDS = {"gain","surge","up","growth","profit","beat","strong","bullish","rise"}
NEGATIVE_WORDS = {"loss","drop","fall","weak","negative","bearish","decline","down"}

# -------------------------------
# SENTIMENT FUNCTION
# -------------------------------
def score_sentiment(text: str) -> int:
    text = text.lower()
    return sum(word in text for word in POSITIVE_WORDS) - sum(word in text for word in NEGATIVE_WORDS)

# -------------------------------
# INITIALIZE FINNHUB CLIENT
# -------------------------------
client = finnhub.Client(api_key=FINNHUB_API_KEY)

# -------------------------------
# STOCK DATA + NEWS + SENTIMENT
# -------------------------------
all_stock_data = []

for ticker in STOCK_TICKERS:
    try:
        quote = client.quote(ticker)
        rec_trends = client.recommendation_trends(ticker)
        try:
            financials = client.financials_reported(ticker)  # only pass ticker
        except Exception:
            financials = []

        # Fetch past year news
        try:
            news = client.company_news(
                ticker,
                _from=(datetime.today()-timedelta(days=365)).strftime("%Y-%m-%d"),
                to=datetime.today().strftime("%Y-%m-%d")
            )
        except Exception:
            news = []

        # Compute sentiment per headline and track over time
        sentiment_records = []
        for article in news:
            score = score_sentiment(article["headline"])
            date = datetime.utcfromtimestamp(article["datetime"])
            sentiment_records.append({"date": date, "score": score})

        # Aggregate average sentiment per month
        if sentiment_records:
            df_sent = pd.DataFrame(sentiment_records)
            df_sent.set_index("date", inplace=True)
            monthly_sentiment = df_sent["score"].resample("M").mean()
        else:
            monthly_sentiment = pd.Series(dtype=float)

        # Aggregate overall sentiment
        avg_score = monthly_sentiment.mean() if not monthly_sentiment.empty else 0
        overall_sentiment = "Bullish" if avg_score>0.5 else "Bearish" if avg_score<-0.5 else "Neutral"

        all_stock_data.append({
            "ticker": ticker,
            "price": quote["c"],
            "change": quote["d"],
            "percent_change": quote["dp"],
            "average_sentiment": avg_score,
            "overall_sentiment": overall_sentiment,
            "recommendations": rec_trends,
            "financials": financials,
            "monthly_sentiment": monthly_sentiment
        })
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")

# -------------------------------
# IPO & Earnings Calendar
# -------------------------------
today_str = datetime.today().strftime("%Y-%m-%d")
try:
    ipo_calendar = client.ipo_calendar(
        _from=today_str,
        to=(datetime.today()+timedelta(days=30)).strftime("%Y-%m-%d")
    )
except Exception:
    ipo_calendar = []

earnings_calendar = []
for ticker in STOCK_TICKERS:
    try:
        earnings = client.earnings_calendar(
            symbol=ticker,
            _from=today_str,
            to=(datetime.today()+timedelta(days=30)).strftime("%Y-%m-%d")
        )
        earnings_calendar.extend(earnings)
    except Exception as e:
        print(f"Error fetching earnings for {ticker}: {e}")

# -------------------------------
# FULL STOCK TABLE
# -------------------------------
rows = []
for stock in all_stock_data:
    rec_summary = ""
    if stock["recommendations"]:
        last_rec = stock["recommendations"][0]
        rec_summary = f"Buy:{last_rec['buy']}, Hold:{last_rec['hold']}, Sell:{last_rec['sell']}"
    row = {
        "Ticker": stock["ticker"],
        "Price": stock["price"],
        "Change": stock["change"],
        "Percent Change": stock["percent_change"],
        "Avg Sentiment": stock["average_sentiment"],
        "Overall Sentiment": stock["overall_sentiment"],
        "Recommendations": rec_summary,
        "Financials Reports": len(stock["financials"]) if stock["financials"] else 0
    }
    rows.append(row)

df_full = pd.DataFrame(rows)
if "Avg Sentiment" in df_full.columns:
    df_full.sort_values("Avg Sentiment", ascending=False, inplace=True)

print("\n=== Full Stock Table ===")
print(df_full.to_string(index=False))

# -------------------------------
# PLOT SENTIMENT TRENDS
# -------------------------------
plt.figure(figsize=(12,6))
for stock in all_stock_data:
    if not stock["monthly_sentiment"].empty:
        stock["monthly_sentiment"].plot(label=stock["ticker"])
plt.title("Monthly Average Sentiment Trends (Past Year)")
plt.ylabel("Sentiment Score")
plt.xlabel("Month")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# IPOs & Earnings
# -------------------------------
print("\n=== Upcoming IPOs (Next 30 days) ===")
for ipo in ipo_calendar[:10]:
    print(f"{ipo['name']} ({ipo['symbol']}), Date: {ipo['date']}")

print("\n=== Upcoming Earnings (Next 30 days) ===")
for e in earnings_calendar[:10]:
    print(f"{e['symbol']} on {e['date']}")