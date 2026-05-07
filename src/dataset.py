"""
Data loading and preprocessing for CodeT5
"""
import json
import re
import os
import torch
from torch.utils.data import Dataset


def parse_schema(sql_context):
    """
    Parse CREATE TABLE statements to extract table and column names.
    Returns a formatted string for the model prompt.
    """
    tables = []
    # Match CREATE TABLE statements
    pattern = r"CREATE TABLE (\w+)\s*\((.*?)\);"
    matches = re.findall(pattern, sql_context, re.IGNORECASE | re.DOTALL)

    for table_name, columns_str in matches:
        # Extract column names (first word before type)
        # Using a simpler split by comma to handle various SQL dialects
        col_defs = columns_str.split(',')
        columns = []
        for col_def in col_defs:
            col_def = col_def.strip()
            if col_def:
                # The first word is usually the column name
                parts = col_def.split()
                if parts:
                    # Ignore constraints like PRIMARY, FOREIGN
                    if parts[0].upper() not in ["PRIMARY", "FOREIGN", "CONSTRAINT", "UNIQUE"]:
                        columns.append(parts[0])

        if columns:
            tables.append(f"Table: {table_name}, Columns: {', '.join(columns)}")

    return " | ".join(tables)


class Text2SQLDataset(Dataset):
    """Dataset for Text2SQL tasks optimized for T5/CodeT5"""

    def __init__(self, data, tokenizer, max_input_length=512, max_output_length=512, is_spider=False):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.is_spider = is_spider

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        if self.is_spider:
            # Spider format: question -> query
            question = item.get('question', '')
            # Spider often provides schema separately, but if not in 'question', we rely on basic prompt
            input_text = f"translate English to SQL: {question}"
            output_text = item.get('query', '')
        else:
            # Custom dataset format
            question = item.get('sql_prompt', '')
            context = item.get('sql_context', '')
            
            # Parse the schema to make it shorter and easier for the model
            schema_info = parse_schema(context)
            if not schema_info:
                # Fallback to raw context if parsing fails
                schema_info = context

            input_text = f"translate English to SQL: Question: {question} Schema: {schema_info}"
            output_text = item.get('sql', '')

        # Tokenize input
        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Tokenize target
        labels = self.tokenizer(
            output_text,
            max_length=self.max_output_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Important: replace pad token id with -100 so cross-entropy loss ignores them
        labels_with_ignore_index = []
        for label in labels["input_ids"][0]:
            if label == self.tokenizer.pad_token_id:
                labels_with_ignore_index.append(-100)
            else:
                labels_with_ignore_index.append(label.item())

        return {
            "input_ids": model_inputs["input_ids"][0],
            "attention_mask": model_inputs["attention_mask"][0],
            "labels": torch.tensor(labels_with_ignore_index, dtype=torch.long)
        }


def load_spider_data(spider_dir, split='train'):
    """Load Spider dataset"""
    if split == 'train':
        file_paths = [
            os.path.join(spider_dir, "train_spider.json"),
            os.path.join(spider_dir, "train_others.json")
        ]
    else:
        file_paths = [os.path.join(spider_dir, "dev.json")]

    data = []
    for fp in file_paths:
        if not os.path.exists(fp):
            print(f"Warning: {fp} not found")
            continue
        with open(fp, 'r', encoding='utf-8') as f:
            items = json.load(f)
            data.extend(items)

    return data


def load_custom_data(data_dir, split='train'):
    """Load your custom dataset"""
    if split == 'test':
        return load_jsonl(os.path.join(data_dir, "test.json"))
    elif split == 'train':
        all_data = []
        for i in range(5):
            fp = os.path.join(data_dir, f"train_{i}.json")
            if os.path.exists(fp):
                all_data.extend(load_jsonl(fp))
        return all_data
    else:
        return load_jsonl(os.path.join(data_dir, f"{split}.json"))


def load_jsonl(path):
    """Load JSONL file"""
    data = []
    if not os.path.exists(path):
        return data
        
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass
    return data