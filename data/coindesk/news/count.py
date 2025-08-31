import os
import json

def count_json_items_in_directory(directory):
    total_items = 0
    # os.walk an t-ainm a th' air an fhearann a tha a' dol tarsainn air na clàran-siubhail gu lèir
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            total_items += len(data)
                        else:
                            print(f"Warning: {file_path} is not a JSON list. Skipping.")
                except json.JSONDecodeError:
                    print(f"Error decoding JSON from {file_path}. Skipping.")
                except Exception as e:
                    print(f"An error occurred with file {file_path}: {e}")
    return total_items

if __name__ == "__main__":
    # A' tòiseachadh bhon eòlaire far a bheil an sgriobt seo
    target_directory = '/Users/tywong/Documents/Project/quantitative_trading/data/coindesk/news/v2'
    total_count = count_json_items_in_directory(target_directory)
    print(f"Total number of items in all JSON files: {total_count}")
