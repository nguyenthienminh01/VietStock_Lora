from unsloth import FastLanguageModel
import torch
import os

# --- Configuration ---
# Path to the folder containing your downloaded adapters from Colab
ADAPTER_PATH = "vn_stock_lora"  # Folder đã download từ Colab
OUTPUT_FILENAME = "vn_stock_gguf"  # Output folder for GGUF files
QUANTIZATION_METHOD = "q4_k_m"  # Good balance between size and quality
MAX_MEMORY_USAGE = 0.75  # Sử dụng 75% RAM (~24GB với 32GB RAM)

def main():
    print(f"Loading adapter from {ADAPTER_PATH}...")
    
    if not os.path.exists(ADAPTER_PATH):
        print(f"Error: Folder '{ADAPTER_PATH}' not found. Please make sure you downloaded it from Colab and unzipped it here.")
        return

    try:
        # Load model and tokenizer
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = ADAPTER_PATH,
            max_seq_length = 2048,
            dtype = None,
            load_in_4bit = True,
        )
        
        print(f"Model loaded successfully. Starting GGUF export ({QUANTIZATION_METHOD})...")
        
        # Export to GGUF với memory limit
        model.save_pretrained_gguf(
            OUTPUT_FILENAME, 
            tokenizer, 
            quantization_method=QUANTIZATION_METHOD,
            maximum_memory_usage=MAX_MEMORY_USAGE,
        )
        
        print(f"Success! Model saved to {OUTPUT_FILENAME}")
        print("You can now use this file with Ollama.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Tip: Make sure you have installed unsloth and its dependencies.")

if __name__ == "__main__":
    main()
