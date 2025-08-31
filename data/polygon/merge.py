import pandas as pd
import os
import re

# --- CONFIGURATION ---
# Manually set the base filename of the CSVs you want to merge.
# Example: If your files are 'data_1.csv', 'data_2.csv', etc., set BASE_FILENAME = "data"
BASE_FILENAME = "SPY_30minute_2024-01-11_2025-07-24"
# --- END OF CONFIGURATION ---


def merge_csv_files(base_filename, output_filename):
    """
    Finds and merges CSV files matching a base name pattern, then saves to a single file.

    Args:
        base_filename (str): The base name of the files to merge 
                             (e.g., 'SPY_30minute_2024-01-11_2025-07-24').
        output_filename (str): The name for the merged output file 
                               (e.g., 'SPY_30minute_2024-01-11_2025-07-24.csv').
    """
    # The script will look for files in its own directory.
    current_directory = os.path.dirname(os.path.abspath(__file__))
    
    # Regex to match files like 'base_filename_1.csv', 'base_filename_2.csv', etc.
    pattern = re.compile(f"^{re.escape(base_filename)}_(\\d+)\\.csv$")

    files_to_merge = []
    for f in os.listdir(current_directory):
        match = pattern.match(f)
        if match:
            # Store the full filename and the page number for sorting
            files_to_merge.append((f, int(match.group(1))))
    
    if not files_to_merge:
        print(f"Error: No files found in '{current_directory}' matching the pattern: {base_filename}_*.csv")
        return

    # Sort the files numerically by their page number
    files_to_merge.sort(key=lambda x: x[1])
    
    df_list = []
    print("Found the following files to merge in order:")
    for file_info in files_to_merge:
        filename = file_info[0]
        print(f"  - {filename}")
        file_path = os.path.join(current_directory, filename)
        df_list.append(pd.read_csv(file_path))

    if df_list:
        # Concatenate all dataframes into a single one
        merged_df = pd.concat(df_list, ignore_index=True)
        
        # As a precaution, drop any duplicate rows that might exist based on the 'Date' column
        merged_df.drop_duplicates(subset=['Date'], keep='first', inplace=True)
        
        # Save the final merged dataframe
        output_path = os.path.join(current_directory, output_filename)
        merged_df.to_csv(output_path, index=False)
        
        print(f"\nSuccessfully merged {len(files_to_merge)} files into '{output_path}'.")
        print(f"Total rows in merged file: {len(merged_df)}")
    else:
        print("No data could be loaded from the found files.")


def main():
    """
    Main function to run the merge process based on the global BASE_FILENAME.
    """
    if not BASE_FILENAME:
        print("Error: Please set the BASE_FILENAME variable at the top of the script.")
        return
        
    # The output filename will be the base filename with a .csv extension.
    output_csv_filename = f"{BASE_FILENAME}.csv"
    
    print(f"Starting merge for base filename: '{BASE_FILENAME}'")
    merge_csv_files(BASE_FILENAME, output_csv_filename)


if __name__ == "__main__":
    main()
