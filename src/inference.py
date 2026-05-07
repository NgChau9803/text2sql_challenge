"""
SQL Generation Inference Script for CodeT5
"""
import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from config import MODEL_CONFIG, DATA_DIR, OUTPUT_DIR
from dataset import parse_schema


def load_model(checkpoint_path=None):
    """Load fine-tuned model"""
    if checkpoint_path is None:
        # Default to the final model saved by Trainer
        checkpoint_path = os.path.join(OUTPUT_DIR, "final_model")
        
        # If final model doesn't exist, try loading base model for testing
        if not os.path.exists(checkpoint_path):
            print(f"Fine-tuned model not found at {checkpoint_path}. Loading base model for testing...")
            checkpoint_path = MODEL_CONFIG['model_name']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading tokenizer and model from {checkpoint_path}...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path)
    
    model = model.to(device)
    model.eval()

    return model, tokenizer, device


def generate_sql(model, tokenizer, input_text, device, max_new_tokens=256):
    """Generate SQL from natural language input using T5"""
    # Encode input
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)

    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            num_beams=4, # Beam search for better quality
            early_stopping=True
        )

    # Decode
    generated_sql = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return generated_sql


def run_inference(test_data=None, output_path=None, checkpoint_path=None):
    """Run inference on test data"""
    model, tokenizer, device = load_model(checkpoint_path)

    if test_data is None:
        test_path = os.path.join(DATA_DIR, "test.json")
        print(f"Loading test data from {test_path}...")
        test_data = load_jsonl(test_path)

    print(f"Running inference on {len(test_data)} examples...")

    results = []
    for item in tqdm(test_data):
        question = item.get('sql_prompt', '')
        context = item.get('sql_context', '')
        
        # Use the same schema parsing logic as training
        schema_info = parse_schema(context)
        if not schema_info:
            schema_info = context
            
        input_text = f"translate English to SQL: Question: {question} Schema: {schema_info}"

        try:
            sql = generate_sql(model, tokenizer, input_text, device)
        except Exception as e:
            print(f"Error generating SQL for item {item.get('id', 'unknown')}: {e}")
            sql = "SELECT * FROM table"  # fallback

        results.append({
            'id': item.get('id', len(results) + 1),
            'answer': sql
        })

    # Save results
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "results_1.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # The challenge requires JSONL format despite the .json extension
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item) + '\n')

    print(f"Results saved to {output_path}")
    return results


def load_jsonl(path):
    """Load JSONL file"""
    data = []
    if not os.path.exists(path):
        print(f"Warning: File not found at {path}")
        return data
        
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass
    return data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None, help="Path to model checkpoint")
    parser.add_argument('--output', type=str, default=None, help="Path to save results (e.g. output/results_1.json)")
    args = parser.parse_args()

    run_inference(output_path=args.output, checkpoint_path=args.checkpoint)