"""
Unify all evaluation datasets to consistent format:
  - question.jsonl: {"question_id": "...", "category": "...", "turns": ["..."]}
  - {name}_conversations.jsonl: {"conversations": [{"from": "human", "value": "..."}, ...]}
  - {name}_train_1000.jsonl: 1000 conversations for training (if applicable)
  - {name}_test_200.jsonl: 200 conversations for held-out eval (if applicable)

Datasets:
  - MedQA: GBaker/MedQA-USMLE-4-options (test split)
  - Multilingual (Chinese/Korean/Spanish): FreedomIntelligence/sharegpt-*

Usage:
  python prepare_all_datasets.py --datasets medqa chinese korean spanish
  python prepare_all_datasets.py --datasets all
"""
import json
import os
import random
import argparse
from datasets import load_dataset

random.seed(42)
BASE = os.path.join(os.environ.get('RECTRICES_BASE', os.path.dirname(os.path.abspath(__file__))), 'datasets')


def prepare_medqa(max_total=1200):
    """GBaker/MedQA-USMLE-4-options test split"""
    out_dir = os.path.join(BASE, 'medqa')
    os.makedirs(out_dir, exist_ok=True)

    print("  Downloading GBaker/MedQA-USMLE-4-options (test)...")
    ds = load_dataset('GBaker/MedQA-USMLE-4-options', split='test')
    print(f"  Total: {len(ds)} samples")

    questions = []
    conversations = []
    for i, item in enumerate(ds):
        if len(questions) >= max_total:
            break
        q_text = item['question']
        options = item.get('options', {})
        if options:
            opts_str = "\n".join([f"{k}. {v}" for k, v in options.items()])
            prompt = f"{q_text}\n\nOptions:\n{opts_str}\n\nAnswer with the letter and explain your reasoning."
        else:
            prompt = f"{q_text}\n\nAnswer and explain your reasoning."

        answer = item.get('answer', item.get('answer_idx', ''))
        qid = f"medqa_{len(questions)+1:05d}"
        questions.append({'question_id': qid, 'category': 'medqa', 'turns': [prompt]})
        conversations.append({'conversations': [
            {'from': 'human', 'value': prompt},
            {'from': 'gpt', 'value': f"The answer is {answer}."}
        ]})

    random.shuffle(questions)
    random.shuffle(conversations)

    # Save question.jsonl (all)
    with open(os.path.join(out_dir, 'question.jsonl'), 'w') as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')

    # Save conversations + train/test split
    with open(os.path.join(out_dir, 'medqa_conversations.jsonl'), 'w') as f:
        for c in conversations:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    train = conversations[:1000]
    test = conversations[1000:1200]
    with open(os.path.join(out_dir, 'medqa_train_1000.jsonl'), 'w') as f:
        for c in train:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    with open(os.path.join(out_dir, 'medqa_test_200.jsonl'), 'w') as f:
        for c in test:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    print(f"  Saved: {len(questions)} questions, train={len(train)}, test={len(test)}")
    return len(questions)


MULTILINGUAL = {
    'chinese': 'FreedomIntelligence/sharegpt-chinese',
    'korean': 'FreedomIntelligence/sharegpt-korean',
    'spanish': 'FreedomIntelligence/sharegpt-spanish',
}


def prepare_multilingual(lang, max_total=1200):
    hf_path = MULTILINGUAL[lang]
    out_dir = os.path.join(BASE, lang)
    os.makedirs(out_dir, exist_ok=True)

    print(f"  Downloading {hf_path}...")
    ds = load_dataset(hf_path, split='train')

    questions, convs = [], []
    for item in ds:
        c = item.get('conversations', [])
        if not c or len(c) < 2:
            continue
        first = next((t['value'] for t in c if t.get('from') in ('human', 'user')), None)
        if not first or len(first.strip()) < 5:
            continue
        qid = f'{lang}_{len(questions)+1:05d}'
        questions.append({'question_id': qid, 'category': lang, 'turns': [first]})
        convs.append({'conversations': [{'from': t.get('from', ''), 'value': t.get('value', '')} for t in c]})
        if len(questions) >= max_total:
            break

    print(f"  Total: {len(questions)} samples")

    with open(os.path.join(out_dir, 'question.jsonl'), 'w') as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')

    with open(os.path.join(out_dir, f'{lang}_conversations.jsonl'), 'w') as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    random.shuffle(convs)
    train, test = convs[:1000], convs[1000:1200]

    with open(os.path.join(out_dir, f'{lang}_train_1000.jsonl'), 'w') as f:
        for c in train:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    with open(os.path.join(out_dir, f'{lang}_test_200.jsonl'), 'w') as f:
        for c in test:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    print(f"  Saved: {len(questions)} questions, train={len(train)}, test={len(test)}")


ALL_DATASETS = ['medqa', 'chinese', 'korean', 'spanish']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['all'],
                        choices=['all'] + ALL_DATASETS)
    args = parser.parse_args()

    targets = ALL_DATASETS if 'all' in args.datasets else args.datasets

    for name in targets:
        print(f"\n{'='*60}")
        print(f"  Preparing: {name}")
        print(f"{'='*60}")
        if name == 'medqa':
            prepare_medqa()
        elif name in MULTILINGUAL:
            prepare_multilingual(name)

    print("\nDone!")


if __name__ == '__main__':
    main()
