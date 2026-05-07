"""
BLEU Evaluation Script for Text2SQL
"""
import json
import os
from typing import List, Dict
import sacrebleu
from tqdm import tqdm

from config import DATA_DIR


def load_predictions(pred_path):
    """Load predictions from JSONL file"""
    predictions = []
    with open(pred_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                predictions.append(json.loads(line))
            except:
                pass
    return predictions


def load_references(data_path):
    """Load reference SQL from test data"""
    references = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                references.append(item.get('sql', ''))
            except:
                pass
    return references


def calculate_bleu(predictions: List[str], references: List[str]) -> Dict:
    """Calculate BLEU score between predictions and references"""
    # sacrebleu expects list of list of references
    refs = [[ref] for ref in references]
    preds = [pred for pred in predictions]

    bleu = sacrebleu.corpus_bleu(preds, refs)

    return {
        'bleu': bleu.score,
        'bleu1': bleu.precisions[0] if len(bleu.precisions) > 0 else 0,
        'bleu2': bleu.precisions[1] if len(bleu.precisions) > 1 else 0,
        'bleu3': bleu.precisions[2] if len(bleu.precisions) > 2 else 0,
        'bleu4': bleu.precisions[3] if len(bleu.precisions) > 3 else 0,
        'brevity_penalty': bleu.bp,
        'translation_length': bleu.translation_length,
        'reference_length': bleu.reference_length
    }


def evaluate_predictions(pred_path, ref_path=None):
    """Evaluate predictions against references"""
    print("Loading predictions...")
    preds = load_predictions(pred_path)

    if ref_path is None:
        ref_path = os.path.join(DATA_DIR, "test.json")

    print("Loading references...")
    refs = load_references(ref_path)

    print(f"Loaded {len(preds)} predictions and {len(refs)} references")

    # Extract prediction SQL strings
    pred_sqls = [p.get('answer', '') for p in preds]

    # Calculate BLEU
    print("Calculating BLEU score...")
    results = calculate_bleu(pred_sqls, refs)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"BLEU Score: {results['bleu']:.2f}")
    print(f"BLEU-1: {results['bleu1']:.2f}")
    print(f"BLEU-2: {results['bleu2']:.2f}")
    print(f"BLEU-3: {results['bleu3']:.2f}")
    print(f"BLEU-4: {results['bleu4']:.2f}")
    print(f"Brevity Penalty: {results['brevity_penalty']:.4f}")
    print(f"Translation Length: {results['translation_length']}")
    print(f"Reference Length: {results['reference_length']}")
    print("=" * 50)

    return results


def show_examples(pred_path, ref_path, num_examples=5):
    """Show some example predictions vs references"""
    preds = load_predictions(pred_path)

    if ref_path is None:
        ref_path = os.path.join(DATA_DIR, "test.json")

    refs = load_references(ref_path)

    print("\n" + "=" * 50)
    print(f"SAMPLE PREDICTIONS (first {num_examples})")
    print("=" * 50)

    for i in range(min(num_examples, len(preds))):
        print(f"\n--- Example {i + 1} ---")
        print(f"ID: {preds[i].get('id', 'unknown')}")
        print(f"Prediction: {preds[i].get('answer', '')}")
        if i < len(refs):
            print(f"Reference:  {refs[i]}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, required=True, help="Path to predictions JSONL file")
    parser.add_argument('--references', type=str, default=None, help="Path to references JSONL file")
    parser.add_argument('--show_examples', action='store_true', help="Show example predictions")
    parser.add_argument('--num_examples', type=int, default=5, help="Number of examples to show")
    args = parser.parse_args()

    results = evaluate_predictions(args.predictions, args.references)

    if args.show_examples:
        show_examples(args.predictions, args.references, args.num_examples)