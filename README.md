# Crypto Sentiment vs Trader Performance
### Decoding Market Psychology Through Quantitative Behavioral Analysis

A professional data science research project exploring the correlation between Bitcoin market sentiment (Fear & Greed Index) and real-world trader profitability. This study identifies non-obvious behavioral patterns and derives actionable, sentiment-aware trading strategies.

## Overview
Market sentiment is often cited as a primary driver of retail behavior, but its direct impact on profitability is rarely quantified. This project analyzes a comprehensive dataset of trader logs to answer a critical question:

**"Do traders perform better by following market sentiment or by acting contrarian?"**

By bridging the gap between psychology and performance, we isolate the specific behaviors that differentiate "Elite" traders from the crowd during high-volatility regimes.

## Datasets
*   **Trader Performance Data**: A granular log of historical trades, including PnL, position size (USD), trade direction, and account identifiers.
*   **Market Sentiment Index**: Daily classifications from the Bitcoin Fear & Greed Index, categorized into Fear, Greed, and extreme regimes.

## Technical Approach
1.  **Data Preprocessing**: Standardizing temporal schemas and cleaning noise from raw trade logs.
2.  **Sentiment Mapping**: Normalizing the 0-100 index into actionable categorical regimes.
3.  **Cross-Domain Integration**: Merging performance metrics with sentiment data based on precise execution timestamps.
4.  **Behavioral Research**: Utilizing quantitative analysis in Jupyter to isolate statistical anomalies in trader behavior.

## Key Insights
*   **The Overtrading Trap**: Average traders execute **65% more trades** during "Fear" periods, leading to higher transaction costs and lower efficiency.
*   **Confidence Bias**: Position sizes typically spike during "Greed" cycles, suggesting a lack of risk discipline during euphoric market phases.
*   **The Elite Alpha**: Top 10% of traders derive their primary edge during **Fear regimes**, while the general crowd extracts most value from **Greed momentum**.
*   **Scaling Ceiling**: Data reveals a "Ceiling of Returns" where increasing position size during Greed does not yield linear profit gains but exponentially increases drawdown risk.
*   **Contrarian Superiority**: Disciplined, contrarian capital allocation during extreme sentiment regimes statistically outperforms crowd-following behavior.

## Strategy Recommendations
*   **Greed Exposure Cap**: Reduce total capital exposure by 40-50% when sentiment reaches "Extreme Greed" (>75) to protect against sudden reversals.
*   **Fear-Regime Allocation**: Increase allocation to high-conviction setups during "Fear" cycles, where payouts per trade are statistically higher.
*   **Frequency Guardrails**: Implement automated limits on daily trading frequency during high-volatility "Panic" cycles to filter out emotional noise.
*   **Consistent Sizing**: Mirror the top-tier behavior by keeping position sizes stable across all market regimes.

## Final Report
The complete quantitative analysis is presented as a structured, research-grade Jupyter Notebook. It includes high-fidelity visualizations, statistical tests, and deep-dive commentary on every psychological discovery.

**Report Path**: `notebooks/sentiment_performance_report.ipynb`

## Project Structure
```text
├── data/       # Raw and processed datasets
├── src/        # Modular preprocessing and utility scripts
├── notebooks/  # Quantitative research reports (Final Report)
├── reports/    # Exported figures and analysis summaries
└── requirements.txt
```

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Process the data:
   ```bash
   python src/data/preprocess.py
   ```
3. Launch the research report:
   ```bash
   jupyter lab notebooks/sentiment_performance_report.ipynb
   ```

## Tech Stack
*   **Language**: Python
*   **Libraries**: Pandas, NumPy, Scikit-learn
*   **Visualization**: Matplotlib, Seaborn
*   **Interface**: Jupyter Notebook / JupyterLab

## Future Improvements
*   **Clustering Models**: Segmenting traders into "Emotional" vs. "Mechanical" cohorts using machine learning.
*   **Real-Time Integration**: Connecting the pipeline to a live WebSocket for real-time sentiment-performance monitoring.
*   **Predictive Delta**: Building a model to predict PnL drawdown based on shifting sentiment momentum.

## Conclusion
This project demonstrates that sentiment is a powerful leading indicator of trader behavior. While the "Crowd" is most reactive during Fear and most overconfident during Greed, disciplined strategies that account for these psychological biases provide a significant competitive advantage.
