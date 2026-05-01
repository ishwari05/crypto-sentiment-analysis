import pandas as pd
import os

def create_features(input_path, output_path):
    """
    Creates lag features and moving averages for sentiment analysis.
    """
    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        return

    df = pd.read_csv(input_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Feature 1: 7-day Moving Average
    df['fng_7d_avg'] = df['value'].rolling(window=7).mean()
    
    # Feature 2: 30-day Moving Average
    df['fng_30d_avg'] = df['value'].rolling(window=30).mean()
    
    # Feature 3: Momentum (change from previous day)
    df['fng_momentum'] = df['value'].diff()
    
    df.to_csv(output_path, index=False)
    print(f"Feature engineering complete. Saved to {output_path}")

if __name__ == "__main__":
    input_path = "data/processed/fear_greed_cleaned.csv"
    output_path = "data/processed/fear_greed_features.csv"
    create_features(input_path, output_path)
