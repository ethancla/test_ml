import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

class ProcessData:
    def __init__(self, data_path='data/housing_data.csv'):
        self.data_path = data_path
        self.scaler = StandardScaler()

    def load_data(self):
        self.df = pd.read_csv(self.data_path)

        print("Data info:")
        print(f"\nStats: {self.df.describe()}")
        print(f"\nColumns: {list(self.df.columns)}")
        print(f"\nShape: {self.df.shape}")
        print(f"\nFirst 5 rows: {self.df.head()}")
        
        return self.df
    
    def clean_data(self):
        print(f"\nMissing values: {self.df.isnull().sum()}")

        # Remove outliers
        Q1 = self.df['MedHouseVal'].quantile(0.25)
        Q3 = self.df['MedHouseVal'].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        original_size = len(self.df)
        self.df = self.df[(self.df['MedHouseVal'] >= lower_bound) & self.df['MedHouseVal'] <= upper_bound]

        print(f"\nRemoved {original_size - len(self.df)} outliers")
        return self.df
    
    def prepare_features(self):
        X = self.df.drop(columns=['MedHouseVal'])
        y = self.df['MedHouseVal']

        # Split train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test
    
if __name__ == "__main__":
    processor = ProcessData()

    df = processor.load_data()
    df_clean = processor.clean_data()

    X_train, X_test, y_train, y_test = processor.prepare_features()

    print(f"\nX_Train shape: {X_train.shape}")
    print(f"\nX_test shape: {X_test.shape}")