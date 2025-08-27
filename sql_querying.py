import psycopg2
import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class HousingDataSQL:
    def __init__(self, host='localhost', database='housing_db', user='postgres', password='your_password', port=5432):
        self.connection_string = f'postgresql://{user}:{password}@{host}:{port}/{database}'
        self.engine = create_engine(self.connection_string)
        print(f"Connection string: postgresql://{user}:***@{host}:{port}/{database}")
    
    def connect(self):
        conn = self.engine.connect()
        print("Connected to PostgreSQL database")
        return conn
        
    def create_table_and_load_data(self, csv_path='data/housing_data.csv'):  # Fixed parameter name
        """Load CSV data into PostgreSQL table"""
        conn = self.connect()
        
        # Load CSV and create table
        df = pd.read_csv(csv_path)
        df.to_sql('housing', conn, if_exists='replace', index=False, method='multi')
        print(f"Loaded {len(df)} records into housing table")
        
        # Create indexes for better performance
        conn.execute("CREATE INDEX IF NOT EXISTS idx_med_house_val ON housing(MedHouseVal);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_location ON housing(Latitude, Longitude);")
        print("Created performance indexes")
        
        conn.close()
    
    def basic_queries(self):
        conn = self.connect()
        if not conn:
            return None

        query1 = """
        SELECT 
            COUNT(*) as total_records,
            ROUND(AVG(MedHouseVal)::numeric, 2) as avg_price,
            ROUND(MIN(MedHouseVal)::numeric, 2) as min_price,
            ROUND(MAX(MedHouseVal)::numeric, 2) as max_price,
            ROUND(STDDEV(MedHouseVal)::numeric, 2) as price_stddev
        FROM housing
        """

        query2 = """
        SELECT 
            MedHouseVal,
            AveRooms,
            AveBedrms,
            Population,
            MedInc,
            Latitude,
            Longitude
        FROM housing
        WHERE MedHouseVal > 3.0
        AND AveRooms > 6
        ORDER BY MedHouseVal DESC
        LIMIT 10
        """
        
        query3 = """
        SELECT 
            CASE 
                WHEN MedHouseVal < 2.0 THEN 'Low'
                WHEN MedHouseVal < 4.0 THEN 'Medium'
                ELSE 'High'
            END as price_category,
            COUNT(*) as count,
            ROUND(AVG(AveRooms)::numeric, 2) as avg_rooms,
            ROUND(AVG(MedInc)::numeric, 2) as avg_income,
            ROUND(AVG(Population)::numeric, 0) as avg_population
        FROM housing
        GROUP BY price_category
        ORDER BY 
            CASE 
                WHEN price_category = 'Low' THEN 1
                WHEN price_category = 'Medium' THEN 2
                ELSE 3
            END
        """

        results = {
            'basic_stats': pd.read_sql_query(query1, conn),
            'filtered_data': pd.read_sql_query(query2, conn),
            'grouped_stats': pd.read_sql_query(query3, conn)
        }

        conn.close()
        return results
    
    def get_full_dataset(self):
        """Load complete dataset for analysis"""
        conn = self.connect()
        query = "SELECT * FROM housing"
        df = pd.read_sql_query(query, conn)
        print(f"Loaded {len(df)} records for analysis")
        conn.close()
        return df
    
    def correlation_analysis(self, df):
        """Find high correlation coefficients"""
        print("\nCORRELATION ANALYSIS")
        print("=" * 50)
        
        # Calculate correlation matrix
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        # Find high correlations (>0.7 or <-0.7)
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    high_corr_pairs.append({
                        'Variable_1': corr_matrix.columns[i],
                        'Variable_2': corr_matrix.columns[j],
                        'Correlation': round(corr_val, 3),
                        'Strength': 'Strong Positive' if corr_val > 0.7 else 'Strong Negative'
                    })
        
        if high_corr_pairs:
            high_corr_df = pd.DataFrame(high_corr_pairs)
            print("HIGH CORRELATIONS (|r| > 0.7):")
            print(high_corr_df.to_string(index=False))
        else:
            print("No strong correlations found (|r| > 0.7)")
        
        # Show correlations with target variable
        target_corr = corr_matrix['MedHouseVal'].drop('MedHouseVal').sort_values(key=abs, ascending=False)
        print(f"\nCORRELATIONS WITH TARGET (MedHouseVal):")
        for var, corr in target_corr.items():
            print(f"  {var:<15}: {corr:>6.3f}")
        
        return corr_matrix, high_corr_pairs
    
    def create_heatmap(self, corr_matrix):
        """Generate correlation heatmap"""
        plt.figure(figsize=(12, 10))
        
        sns.heatmap(corr_matrix, 
                   annot=True, 
                   cmap='RdBu_r', 
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={'shrink': 0.8})
        
        plt.title('Housing Data Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def generate_histograms(self, df):
        """Generate histograms for all numerical features"""
        print("\nFEATURE DISTRIBUTION ANALYSIS")
        print("=" * 50)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Create subplots
        n_cols = 3
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.ravel() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, col in enumerate(numeric_cols):
            ax = axes[i]
            
            # Histogram with KDE
            ax.hist(df[col].dropna(), bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
            
            # Add KDE curve
            df[col].dropna().plot.kde(ax=ax, color='red', linewidth=2)
            
            ax.set_title(f'{col} Distribution', fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Density')
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplots
        for i in range(len(numeric_cols), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.show()
    
    def skewness_analysis(self, df):
        """Analyze skewness of features"""
        print("\nSKEWNESS ANALYSIS")
        print("=" * 50)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        skewness_results = []
        
        for col in numeric_cols:
            skew_val = stats.skew(df[col].dropna())
            
            # Interpret skewness
            if abs(skew_val) < 0.5:
                interpretation = "Approximately symmetric"
            elif abs(skew_val) < 1:
                interpretation = "Moderately skewed"
            else:
                interpretation = "Highly skewed"
            
            direction = "Right" if skew_val > 0 else "Left" if skew_val < 0 else "Symmetric"
            
            skewness_results.append({
                'Feature': col,
                'Skewness': round(skew_val, 3),
                'Direction': direction,
                'Interpretation': interpretation
            })
        
        skewness_df = pd.DataFrame(skewness_results)
        skewness_df = skewness_df.sort_values('Skewness', key=abs, ascending=False)
        
        print(skewness_df.to_string(index=False))
        
        # Highlight highly skewed features
        highly_skewed = skewness_df[abs(skewness_df['Skewness']) > 1]
        if not highly_skewed.empty:
            print(f"\nHIGHLY SKEWED FEATURES (|skew| > 1):")
            print(highly_skewed[['Feature', 'Skewness']].to_string(index=False))
        
        return skewness_df
    
    def create_boxplots(self, df):
        """Generate box plots for outlier detection"""
        print("\nBOX PLOT ANALYSIS (Outlier Detection)")
        print("=" * 50)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Create subplots
        n_cols = 3
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.ravel() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        outlier_summary = []
        
        for i, col in enumerate(numeric_cols):
            ax = axes[i]
            
            # Create box plot
            box_plot = ax.boxplot(df[col].dropna(), patch_artist=True)
            box_plot['boxes'][0].set_facecolor('lightblue')
            box_plot['boxes'][0].set_alpha(0.7)
            
            # Calculate outliers using IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
            outlier_percentage = (len(outliers) / len(df)) * 100
            
            outlier_summary.append({
                'Feature': col,
                'Outlier_Count': len(outliers),
                'Outlier_Percentage': round(outlier_percentage, 2),
                'Lower_Bound': round(lower_bound, 2),
                'Upper_Bound': round(upper_bound, 2)
            })
            
            ax.set_title(f'{col}\n({len(outliers)} outliers, {outlier_percentage:.1f}%)', fontweight='bold')
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplots
        for i in range(len(numeric_cols), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.show()
        
        # Print outlier summary
        outlier_df = pd.DataFrame(outlier_summary)
        outlier_df = outlier_df.sort_values('Outlier_Percentage', ascending=False)
        print("\nOUTLIER SUMMARY:")
        print(outlier_df.to_string(index=False))
        
        return outlier_df
    
    def comprehensive_eda_report(self):
        """Complete EDA pipeline"""
        print("COMPREHENSIVE EDA REPORT")
        print("=" * 60)
        
        # Load data
        df = self.get_full_dataset()
        
        print(f"Dataset Overview: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Missing Values: {df.isnull().sum().sum()} total")
        
        # Correlation Analysis
        corr_matrix, high_corr_pairs = self.correlation_analysis(df)
        
        # Generate Heatmap
        print("\nGenerating correlation heatmap...")
        self.create_heatmap(corr_matrix)
        
        # Feature Distributions
        print("\nGenerating feature distributions...")
        self.generate_histograms(df)
        
        # Skewness Analysis
        skewness_df = self.skewness_analysis(df)
        
        # Box Plots for Outliers
        outlier_df = self.create_boxplots(df)
        
        # ML Engineering Recommendations
        print("\nML ENGINEERING RECOMMENDATIONS")
        print("=" * 50)
        
        # Highly correlated features
        if high_corr_pairs:
            print("MULTICOLLINEARITY DETECTED:")
            for pair in high_corr_pairs:
                print(f"   Remove {pair['Variable_2']} (r={pair['Correlation']} with {pair['Variable_1']})")
        
        # Skewed features
        highly_skewed = skewness_df[abs(skewness_df['Skewness']) > 1]['Feature'].tolist()
        if highly_skewed:
            print(f"\nAPPLY LOG TRANSFORMATION: {', '.join(highly_skewed)}")
        
        # Features with many outliers
        high_outlier_features = outlier_df[outlier_df['Outlier_Percentage'] > 5]['Feature'].tolist()
        if high_outlier_features:
            print(f"\nCONSIDER OUTLIER TREATMENT: {', '.join(high_outlier_features)}")
        
        # Feature scaling recommendation
        print(f"\nSCALING RECOMMENDATION: Use StandardScaler (features have different scales)")
        
        return {
            'correlations': corr_matrix,
            'skewness': skewness_df,
            'outliers': outlier_df,
            'recommendations': {
                'remove_features': [pair['Variable_2'] for pair in high_corr_pairs],
                'transform_features': highly_skewed,
                'outlier_features': high_outlier_features
            }
        }
    
if __name__ == "__main__":
    # Initialize SQL handler
    sql_handler = HousingDataSQL(
        host='localhost',
        database='housing_db', 
        user='postgres',
        password='your_password'
    )
    
    # Load data (run once)
    # sql_handler.create_table_and_load_data()
    
    # Run basic SQL analysis
    print("Running SQL Analysis...")
    sql_handler.basic_queries()
    
    # Run comprehensive EDA
    print("\n" + "="*60)
    results = sql_handler.comprehensive_eda_report()