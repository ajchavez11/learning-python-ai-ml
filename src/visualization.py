# src/visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style='whitegrid')

def plot_price_distribution(df: pd.DataFrame, log_scale: bool = False):
    plt.figure(figsize=(8,5))
    if log_scale:
        sns.histplot(df['price'].dropna().apply(lambda x: np.log1p(x)), kde=True)
        plt.xlabel('log(1 + price)')
    else:
        sns.histplot(df['price'].dropna(), kde=True)
        plt.xlabel('price')
    plt.title('Price Distribution')
    plt.tight_layout()
    return plt.gcf()

def plot_price_vs_horsepower(df: pd.DataFrame):
    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x='horsepower', y='price', hue='fuel_type', alpha=0.8)
    plt.title('Price vs Horsepower')
    plt.xlabel('Horsepower (hp)')
    plt.ylabel('Price (currency units)')
    plt.tight_layout()
    return plt.gcf()

def plot_correlation_heatmap(df: pd.DataFrame):
    num = df.select_dtypes(include='number')
    plt.figure(figsize=(10, 8))
    sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='vlag', center=0)
    plt.title('Correlation Matrix')
    plt.tight_layout()
    return plt.gcf()

