import numpy as np
import pandas as pd
from feature_extract import extract_all_features
import json

def load_feature_data(file_path):
    """Load JSON format feature data"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def calculate_feature_ranges(json_path, L0=4.0, V0=1.0):
    """
    Calculate feature ranges and distribution centers for all samples

    Parameters:
        json_path: Path to JSON data file (feature_data.json)
        L0: Initial length
        V0: Volume

    Returns:
        DataFrame containing statistical information for each feature
    """
    # Load all data
    data_dict = load_feature_data(json_path)

    # Extract features for all samples
    all_features = []
    for sample_name, sample_data in data_dict.items():
        # Extract density
        rho_r = sample_data.get('density', 1.0)

        # Extract features
        features_df = extract_all_features(sample_data, L0=L0, rho_r=rho_r, V0=V0)
        feature_dict = dict(zip(features_df['Feature'], features_df['Value']))
        feature_dict['sample_name'] = sample_name
        feature_dict['density'] = rho_r
        all_features.append(feature_dict)

    # Convert to DataFrame
    df = pd.DataFrame(all_features)

    # Move sample_name to first column
    cols = ['sample_name'] + [col for col in df.columns if col != 'sample_name']
    df = df[cols]

    # Calculate statistics (exclude sample_name column)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats = pd.DataFrame({
        'Feature': numeric_cols,
        'Min': df[numeric_cols].min().values,
        'Max': df[numeric_cols].max().values,
        'Range': (df[numeric_cols].max() - df[numeric_cols].min()).values,
        'Mean': df[numeric_cols].mean().values,
        'Median': df[numeric_cols].median().values,
        'Std': df[numeric_cols].std().values,
        'Q25': df[numeric_cols].quantile(0.25).values,
        'Q75': df[numeric_cols].quantile(0.75).values
    })

    return stats, df

def main():
    # Set parameters
    json_path = "feature_data.json"
    L0 = 4.0
    V0 = 1.0

    print("Calculating feature ranges and distribution centers...")
    stats, features_df = calculate_feature_ranges(json_path, L0, V0)

    # Display results
    print("\n" + "="*100)
    print("Feature Statistics")
    print("="*100)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.float_format', '{:.4f}'.format)
    print(stats.to_string(index=False))

    # Save results
    stats.to_csv("feature_ranges.csv", index=False, encoding='utf-8-sig')
    features_df.to_csv("all_features.csv", index=False, encoding='utf-8-sig')

    print("\n" + "="*100)
    print("Results saved to:")
    print("  - feature_ranges.csv (Feature statistics)")
    print("  - all_features.csv (All sample feature values)")
    print(f"\nTotal samples: {len(features_df)}")

if __name__ == "__main__":
    main()
