import os
import pandas as pd
import json

# Configuration
INPUT_DIR = "d:/FinGPT/data/raw"
OUTPUT_FILE = "d:/FinGPT/data/dataset.jsonl"
WINDOW_SIZE = 5 # Number of past days to include in input

def create_prompt(symbol, past_data, target_data):
    # Format past data as a string
    past_str = ""
    for _, row in past_data.iterrows():
        past_str += f"Date: {row['time']}, Open: {row['open']}, High: {row['high']}, Low: {row['low']}, Close: {row['close']}, Volume: {row['volume']}\n"
    
    # Format target data
    target_str = f"Date: {target_data['time']}, Open: {target_data['open']}, High: {target_data['high']}, Low: {target_data['low']}, Close: {target_data['close']}, Volume: {target_data['volume']}"

    # Construct the instruction
    instruction = f"Analyze the recent price history for {symbol} and predict the next day's trading data."
    
    return {
        "instruction": instruction,
        "input": past_str.strip(),
        "output": target_str
    }

def process_file(filepath):
    try:
        df = pd.read_csv(filepath)
        # Ensure data is sorted by date
        if 'time' in df.columns:
             df = df.sort_values('time')
        
        examples = []
        for i in range(WINDOW_SIZE, len(df)):
            past_data = df.iloc[i-WINDOW_SIZE:i]
            target_data = df.iloc[i]
            
            # Extract symbol from filename
            symbol = os.path.basename(filepath).replace('.csv', '')
            
            example = create_prompt(symbol, past_data, target_data)
            examples.append(example)
            
        return examples
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return []

def main():
    all_examples = []
    
    if not os.path.exists(INPUT_DIR):
        print(f"Input directory {INPUT_DIR} does not exist.")
        return

    for filename in os.listdir(INPUT_DIR):
        if filename.endswith(".csv"):
            filepath = os.path.join(INPUT_DIR, filename)
            print(f"Processing {filename}...")
            examples = process_file(filepath)
            all_examples.extend(examples)
            
    # Save to JSONL
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for example in all_examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
            
    print(f"Saved {len(all_examples)} examples to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
