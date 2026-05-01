import pandas as pd
import numpy as np
import logging
import os
from datetime import datetime

# Setup logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def standardize_columns(df):
    """
    Standardize column names: lowercase, strip spaces, replace spaces with underscores.
    """
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    return df

def clean_trader_data(df):
    """
    Cleans trader dataset: standardizes columns, handles types, and removes nulls.
    """
    initial_rows = len(df)
    logger.info(f"Initial trader rows: {initial_rows}")

    # 1. Standardize column names
    df = standardize_columns(df)

    # 2. Rename key columns
    rename_map = {
        "closed_pnl": "pnl",
        "size_usd": "size_usd",
        "size_tokens": "size_tokens",
        "timestamp_ist": "timestamp_ist"
    }
    df = df.rename(columns=rename_map)

    # 3. Timestamp handling (using timestamp_ist as main)
    df["timestamp_ist"] = pd.to_datetime(df["timestamp_ist"], errors="coerce")
    
    # 4. Drop critical nulls
    df = df.dropna(subset=["timestamp_ist", "pnl"])
    
    # 5. Extract trade date for merging
    df["trade_date"] = df["timestamp_ist"].dt.date

    # 6. Numeric conversions
    numeric_cols = ["execution_price", "size_tokens", "size_usd", "pnl", "fee"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 7. Feature Creation
    df["is_profitable"] = (df["pnl"] > 0).astype(int)
    df["trade_value"] = df["size_usd"]
    
    # Encode Side (Direction)
    if "side" in df.columns:
        side_map = {"BUY": 1, "SELL": -1}
        df["trade_direction"] = df["side"].str.upper().map(side_map)
    
    logger.info(f"Trader rows after cleaning: {len(df)} (Dropped {initial_rows - len(df)} rows)")
    return df

def clean_sentiment_data(df):
    """
    Cleans sentiment dataset: keeps date and classification, encodes sentiment.
    """
    initial_rows = len(df)
    logger.info(f"Initial sentiment rows: {initial_rows}")

    # 1. Standardize column names
    df = standardize_columns(df)

    # 2. Rename columns to expected names
    # fear_greed_raw.csv uses 'timestamp' for date and 'value_classification' for classification
    rename_map = {
        "timestamp": "date",
        "value_classification": "classification"
    }
    df = df.rename(columns=rename_map)

    # 3. Date handling
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    else:
        logger.warning("Column 'date' (or 'timestamp') not found in sentiment data.")
    
    # 4. Filter to necessary columns only
    # We use list comprehension to safely pick columns if they exist
    cols_to_keep = [c for c in ["date", "classification"] if c in df.columns]
    df = df[cols_to_keep]

    # 5. Encode classification
    # We use string matching to handle 'Extreme Fear', 'Fear', etc.
    if "classification" in df.columns:
        def encode_sentiment(s):
            if pd.isna(s): return np.nan
            s = str(s).upper()
            if "FEAR" in s: return 0
            if "GREED" in s: return 1
            return np.nan # For 'Neutral' or other values
        
        df["classification_encoded"] = df["classification"].apply(encode_sentiment)

    # 6. Drop null dates if any
    if "date" in df.columns:
        df = df.dropna(subset=["date"])

    logger.info(f"Sentiment rows after cleaning: {len(df)}")
    return df

def merge_data(trader_df, sentiment_df):
    """
    Performs left join on trade_date == date and validates sentiment coverage.
    """
    logger.info("Starting merge of trader and sentiment data...")

    # Left Join
    merged_df = pd.merge(
        trader_df, 
        sentiment_df, 
        left_on="trade_date", 
        right_on="date", 
        how="left"
    )

    # Validate missing sentiment
    missing_sentiment_pct = (merged_df["classification"].isnull().sum() / len(merged_df)) * 100
    logger.info(f"Merge complete. Rows: {len(merged_df)}")
    logger.info(f"Missing sentiment values: {missing_sentiment_pct:.2f}%")

    if missing_sentiment_pct > 20:
        logger.warning(f"CRITICAL: Over 20% of trades are missing sentiment data ({missing_sentiment_pct:.2f}%)")
    else:
        logger.info("Sentiment coverage is healthy (below 20% missing).")

    return merged_df

def clean_final_classification(df):
    """
    Final cleaning of classification columns after merging.
    1. Rename columns: classification -> classification_raw, classification_encoded -> classification
    2. Drop Neutral values (where classification is NaN)
    3. Validation checks
    """
    initial_rows = len(df)
    logger.info("Applying final classification cleaning...")

    # 1. Rename columns
    rename_map = {
        "classification": "classification_raw",
        "classification_encoded": "classification"
    }
    df = df.rename(columns=rename_map)

    # 2. Drop rows where classification (encoded) is NaN
    # This removes Neutral and any missing values
    df = df.dropna(subset=["classification"])
    
    dropped_rows = initial_rows - len(df)
    logger.info(f"Dropped {dropped_rows} rows due to Neutral/NaN classification.")

    # 3. Validation
    if "classification" in df.columns:
        logger.info("Final classification value counts (should only be 0 and 1):")
        print(df["classification"].value_counts())
        
        # Check if only 0 and 1 exist
        unique_vals = df["classification"].unique()
        if not set(unique_vals).issubset({0.0, 1.0}):
            logger.warning(f"Unexpected values found in classification: {unique_vals}")

    return df

def run_pipeline(trader_path, sentiment_path, output_path):
    """
    Main execution pipeline.
    """
    try:
        # Load Data
        logger.info(f"Loading data from {trader_path} and {sentiment_path}")
        trader_raw = pd.read_csv(trader_path)
        sentiment_raw = pd.read_csv(sentiment_path)

        # Process
        trader_clean = clean_trader_data(trader_raw)
        sentiment_clean = clean_sentiment_data(sentiment_raw)

        # Merge
        merged_df = merge_data(trader_clean, sentiment_clean)

        # Final Classification Cleaning
        final_df = clean_final_classification(merged_df)

        # Final Summary
        logger.info("Top 5 rows of merged and cleaned data:")
        print(final_df.head().to_string())

        if "classification" in final_df.columns:
            logger.info("Final Classification (Encoded) value counts:")
            print(final_df["classification"].value_counts())

        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        final_df.to_csv(output_path, index=False)
        logger.info(f"Pipeline finished. Final dataset saved to: {output_path}")

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)

if __name__ == "__main__":
    # Define paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    TRADER_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "trader_data.csv")
    SENTIMENT_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "fear_greed_raw.csv")
    OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "merged_data.csv")

    # Run
    run_pipeline(TRADER_DATA_PATH, SENTIMENT_DATA_PATH, OUTPUT_PATH)
