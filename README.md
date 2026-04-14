# FICO Score Bucketing & Mortgage Default Prediction

This project implements an optimized data-driven approach to convert continuous credit scores into categorical "buckets" for mortgage risk assessment. It utilizes a **Decision Tree** algorithm to find optimal split points that maximize predictive power for Probability of Default (PD).

## Project Overview
The objective is to assist a risk management team in analyzing a mortgage portfolio. Since many machine learning architectures require categorical inputs, we transform continuous **FICO scores (300-850)** into discrete bins. 

Instead of arbitrary manual binning, this tool uses a mathematical approach to ensure that each bin provides the highest distinction between "good" and "bad" (defaulted) borrowers.

## Key Features
- **Optimal Binning**: Uses `Scikit-Learn`'s Decision Tree with **Entropy** criterion (mathematically equivalent to maximizing Log-Likelihood) to find the best cut-points.
- **Data Quantization**: Employs `pandas.cut` to map raw scores into logical categories.
- **Risk Analysis**: Automatically calculates the **Probability of Default (PD)** for each bucket based on historical data.
- **Validation**: Ensures the monotonicity of risk (lower FICO scores = higher PD).

## Getting Started

### Prerequisites
- Python 3.x
- Pandas
- Scikit-Learn
- NumPy
