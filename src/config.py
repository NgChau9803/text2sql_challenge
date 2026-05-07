"""
Text2SQL Configuration
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
SPIDER_DIR = os.path.join(DATA_DIR, "spider_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Model architecture
MODEL_CONFIG = {
    "model_name": "Salesforce/codet5-base",
    "max_seq_length": 512,
}

# Training config
TRAIN_CONFIG = {
    "batch_size": 5,  # Increased to use more VRAM
    "gradient_accumulation_steps": 6, # Effective batch size 30
    "learning_rate": 5e-5,
    "num_epochs": 3,
    "warmup_steps": 500,
    "eval_interval": 500,
    "save_interval": 500, # Save every 500 steps (approx every 40 mins)

    "fp16": True, # Mixed precision
}

# Gemini config
GEMINI_CONFIG = {
    "model_name": "gemini-3.1-flash-lite",
    "temperature": 0.3,
    "max_output_tokens": 1024,
}