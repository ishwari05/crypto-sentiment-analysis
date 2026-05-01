import pandas as pd
import requests
import os

def fetch_fear_greed_index():
    """
    Fetches the Crypto Fear & Greed Index from Alternative.me API.
    """
    url = "https://api.alternative.me/fng/?limit=0"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()['data']
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        return df
    else:
        print("Error fetching data")
        return None

def save_raw_data(df, filename="fear_greed_raw.csv"):
    """
    Saves the dataframe to the raw data directory.
    """
    path = os.path.join("data", "raw", filename)
    df.to_csv(path, index=False)
    print(f"Data saved to {path}")

if __name__ == "__main__":
    # Example usage
    df = fetch_fear_greed_index()
    if df is not None:
        save_raw_data(df)
