import pandas as pd
import glob
import os

def print_z_distribution(df, column_name):
    """
    Prints the distribution of a 'z' column based on specified bins.
    Bins are: <= -1, >-1 and <1, >=1
    """
    if column_name in df.columns:
        print(f"'{column_name}' 列的值分布 (<= -2, >-2 & <2, >= 2):")
        series = df[column_name].dropna()
        total_count = len(series)

        if total_count == 0:
            print(f"  '{column_name}' 列没有数据。")
            print("\n")
            return

        le_minus_2 = (series <= -2).sum()
        between = ((series > -2) & (series < 2)).sum()
        ge_2 = (series >= 2).sum()

        print(f"  <= -2:       {le_minus_2:8d} ({le_minus_2 / total_count:.2%})")
        print(f"  >-2 and <2:  {between:8d} ({between / total_count:.2%})")
        print(f"  >= 2:        {ge_2:8d} ({ge_2 / total_count:.2%})")
        print("\n")


def check_parquet_distribution():
    """
    Checks the distribution of specified columns in all parquet files
    in the current directory.
    """
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Find all parquet files in the directory
    parquet_files = glob.glob(os.path.join(current_dir, '*.parquet'))

    if not parquet_files:
        print(f"在目录 {current_dir} 中没有找到任何 .parquet 文件。")
        return

    print(f"找到了 {len(parquet_files)} 个 .parquet 文件。")

    # Read and concatenate all parquet files
    df_list = [pd.read_parquet(file) for file in parquet_files]
    combined_df = pd.concat(df_list, ignore_index=True)

    print(f"所有文件总计包含 {len(combined_df)} 行数据。")

    # Columns to analyze
    columns_to_analyze = ['sign_1h', 'z_1h', 'sign_8h', 'z_8h']

    # Filter for columns that actually exist in the DataFrame
    existing_columns = [col for col in columns_to_analyze if col in combined_df.columns]

    if not existing_columns:
        print(f"指定的列 {columns_to_analyze} 在 Parquet 文件中都不存在。")
        return

    print("\n--- 指定列的数据分布情况 ---")
    print(combined_df[existing_columns].describe())
    print("\n" + "="*50 + "\n")

    # Check value counts for sign columns
    if 'sign_1h' in existing_columns:
        print("'sign_1h' 列的值分布:")
        print(combined_df['sign_1h'].value_counts(normalize=True))
        print("\n")

    if 'sign_8h' in existing_columns:
        print("'sign_8h' 列的值分布:")
        print(combined_df['sign_8h'].value_counts(normalize=True))
        print("\n")

    print_z_distribution(combined_df, 'z_1h')
    print_z_distribution(combined_df, 'z_8h')


if __name__ == '__main__':
    check_parquet_distribution()
