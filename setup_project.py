import os
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
import sqlite3

def setup_project():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('notebooks', exist_ok=True)

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    df.to_csv('data/housing_data.csv', index=False)

    conn = sqlite3.connect('data/housing.db')
    df.to_sql('housing', conn, if_exists='replace', index=False)
    conn.close()

    print("Project setup complete!")
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")

if __name__ == "__main__":
    setup_project()
    