"""
Training script for Text2SQL using CodeT5 and Hugging Face Trainer
"""
import os
import torch
import logging
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments
)

from config import MODEL_CONFIG, TRAIN_CONFIG, DATA_DIR, SPIDER_DIR, OUTPUT_DIR
from dataset import Text2SQLDataset, load_spider_data, load_custom_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 50)
    logger.info("Starting Fine-tuning of CodeT5")
    logger.info("=" * 50)

    # 1. Load Tokenizer and Model
    model_name = MODEL_CONFIG['model_name']
    logger.info(f"Loading tokenizer and model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # 2. Load Data
    logger.info("Loading datasets...")
    spider_data = load_spider_data(SPIDER_DIR, split='train')
    custom_data = load_custom_data(DATA_DIR, split='train')
    
    logger.info(f"Loaded {len(spider_data)} Spider examples and {len(custom_data)} Custom examples.")

    # Split custom data for validation (95/5 split)
    split_idx = int(len(custom_data) * 0.95)
    train_custom_data = custom_data[:split_idx]
    val_custom_data = custom_data[split_idx:]

    # 3. Create PyTorch Datasets
    max_seq_length = MODEL_CONFIG['max_seq_length']
    
    train_spider_dataset = Text2SQLDataset(
        spider_data, tokenizer, max_input_length=max_seq_length, max_output_length=max_seq_length, is_spider=True
    )
    train_custom_dataset = Text2SQLDataset(
        train_custom_data, tokenizer, max_input_length=max_seq_length, max_output_length=max_seq_length, is_spider=False
    )
    val_dataset = Text2SQLDataset(
        val_custom_data, tokenizer, max_input_length=max_seq_length, max_output_length=max_seq_length, is_spider=False
    )

    # Combine Spider and Custom training datasets
    train_dataset = torch.utils.data.ConcatDataset([train_spider_dataset, train_custom_dataset])
    logger.info(f"Total training examples: {len(train_dataset)}")
    logger.info(f"Total validation examples: {len(val_dataset)}")

    # 4. Setup Training Arguments
    # Check if we should save to Google Drive for persistence
    output_dir = os.environ.get('COLAB_OUTPUT_DIR', OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=TRAIN_CONFIG['batch_size'],
        per_device_eval_batch_size=TRAIN_CONFIG['batch_size'],
        gradient_accumulation_steps=TRAIN_CONFIG['gradient_accumulation_steps'],
        learning_rate=TRAIN_CONFIG['learning_rate'],
        num_train_epochs=TRAIN_CONFIG['num_epochs'],
        warmup_steps=TRAIN_CONFIG['warmup_steps'],
        fp16=TRAIN_CONFIG.get('fp16', True),
        evaluation_strategy="steps",
        eval_steps=TRAIN_CONFIG['eval_interval'],
        save_strategy="steps",
        save_steps=TRAIN_CONFIG['save_interval'],
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50, # More frequent logging
        save_total_limit=2, # Keep fewer checkpoints to save Drive space
        load_best_model_at_end=True,
        predict_with_generate=True,
        report_to="tensorboard",
        dataloader_num_workers=2, # Speed up data loading
        resume_from_checkpoint=True # Auto-resume if checkpoint exists
    )

    # 5. Initialize Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # 6. Train
    logger.info("Starting training...")
    # Check if there's a checkpoint to resume from
    last_checkpoint = None
    if os.path.isdir(output_dir):
        checkpoints = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
        if checkpoints:
            last_checkpoint = max(checkpoints, key=os.path.getmtime)
            logger.info(f"Resuming from last checkpoint: {last_checkpoint}")

    trainer.train(resume_from_checkpoint=last_checkpoint)

    # 7. Save final model
    logger.info("Saving final model...")
    final_model_path = os.path.join(output_dir, "final_model")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    logger.info(f"Training complete! Model saved to {final_model_path}")

if __name__ == "__main__":
    main()