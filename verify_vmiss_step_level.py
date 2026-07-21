"""
Step-level V_miss using eagenerate trace.
Patches cnets to support head_dim != hidden_size // num_heads (Qwen3 GQA).

Usage:
  python verify_vmiss_step_level.py --model llama
  python verify_vmiss_step_level.py --model qwen3
  python verify_vmiss_step_level.py --model llama --datasets chinese korean --max-questions 200
  python verify_vmiss_step_level.py --model qwen3 --datasets medqa spanish --gpu 1
"""
import sys
import os
import json
import time
import math
import argparse
import torch
import torch.nn as nn

BASE_DIR = os.environ.get('RECTRICES_BASE', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE'))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE', 'eagle', 'traineagle3'))
sys.path.insert(0, BASE_DIR)

# --- Monkey-patch cnets.LlamaAttention to support explicit head_dim ---
import eagle.model.cnets as cnets

def _patched_attention_init(self, config):
    nn.Module.__init__(self)
    self.config = config
    self.hidden_size = config.hidden_size
    self.num_heads = config.num_attention_heads
    self.num_key_value_heads = config.num_key_value_heads
    if hasattr(config, 'head_dim') and config.head_dim is not None:
        self.head_dim = config.head_dim
    else:
        self.head_dim = self.hidden_size // self.num_heads
    self.num_key_value_groups = self.num_heads // self.num_key_value_heads
    self.max_position_embeddings = config.max_position_embeddings

    self.q_proj = nn.Linear(self.hidden_size * 2, self.num_heads * self.head_dim, bias=False)
    self.k_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
    self.v_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
    self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
    self._init_rope()

cnets.LlamaAttention.__init__ = _patched_attention_init

import torch.nn.functional as F

def _patched_attention_forward(self, hidden_states, attention_mask=None, position_ids=None,
                                past_key_value=None, output_attentions=False, use_cache=False):
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = cnets.apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    if past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)

    past_key_value = (key_states, value_states) if use_cache else None

    key_states = cnets.repeat_kv(key_states, self.num_key_value_groups)
    value_states = cnets.repeat_kv(value_states, self.num_key_value_groups)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
    attn_output = self.o_proj(attn_output)

    return attn_output, None, past_key_value

cnets.LlamaAttention.forward = _patched_attention_forward
# --- End patch ---

from eagle.model.ea_model import EaModel

def _p(rel):
    return os.path.join(BASE_DIR, rel)

MODELS = {
    'llama': {
        'base': _p('models/Llama-3.1-8B-Instruct'),
        'eagle3': _p('models/EAGLE3-LLaMA3.1-Instruct-8B'),
        'system_prompt': "You are a helpful assistant.",
        'is_llama': True,
    },
    'qwen3': {
        'base': _p('models/Qwen3-4B'),
        'eagle3': _p('models/Qwen3-4B_eagle3'),
        'system_prompt': None,
        'is_llama': False,
    },
}

DATASETS = {
    'mt_bench': _p('datasets/mt_bench/question.jsonl'),
    'medqa': _p('datasets/medqa/medqa_test_200.jsonl'),
    'chinese': _p('datasets/chinese/chinese_test_200.jsonl'),
    'korean': _p('datasets/korean/korean_test_200.jsonl'),
    'spanish': _p('datasets/spanish/spanish_test_200.jsonl'),
}

dtype = torch.bfloat16


def load_questions(path, max_n):
    questions = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if 'turns' not in d:
                convs = d.get('conversations', [])
                first = next((c['value'] for c in convs if c.get('from') in ('human', 'user')), None)
                if first:
                    d = {'turns': [first]}
                else:
                    continue
            questions.append(d)
            if len(questions) >= max_n:
                break
    return questions


def eval_dataset(model, tokenizer, questions, dataset_name, is_llama=False, max_new_tokens=256, device="cuda:0"):
    total_steps = 0
    vmiss_steps = 0
    all_accepts = []
    total_tokens = 0
    total_time = 0.0

    msg = [{"role": "user", "content": questions[0]["turns"][0]}]
    if is_llama:
        msg = [{"role": "system", "content": "You are a helpful assistant."}] + msg
        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    else:
        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    input_ids = tokenizer([prompt], add_special_tokens=False).input_ids
    for _ in range(2):
        try:
            model.eagenerate(torch.as_tensor(input_ids).to(device), temperature=0.0, log=True,
                             is_llama3=True, max_new_tokens=32)
        except Exception as e:
            print(f"  Warmup error: {e}")
            break

    for i, q in enumerate(questions):
        prompt_text = q['turns'][0]
        messages = [{"role": "user", "content": prompt_text}]
        if is_llama:
            messages = [{"role": "system", "content": "You are a helpful assistant."}] + messages
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        input_ids = tokenizer([prompt], add_special_tokens=False).input_ids

        try:
            torch.cuda.synchronize()
            t0 = time.time()
            _, new_token, idx, trace = model.eagenerate(
                torch.as_tensor(input_ids).to(device), temperature=0.0, log=True,
                is_llama3=True, max_new_tokens=max_new_tokens, return_trace=True)
            torch.cuda.synchronize()
            total_time += time.time() - t0
            total_tokens += int(new_token)
        except Exception as e:
            print(f"  Q{i}: error - {e}")
            continue

        for step in trace:
            total_steps += 1
            all_accepts.append(step['accept_length'])
            if step.get('verifier_target_reachable') == False:
                vmiss_steps += 1

        if (i + 1) % 10 == 0:
            running_vmiss = vmiss_steps / total_steps if total_steps > 0 else 0
            running_tau = (sum(all_accepts) + len(all_accepts)) / len(all_accepts) if all_accepts else 0
            print(f"  [{i+1}/{len(questions)}] V_miss={running_vmiss*100:.1f}%, τ={running_tau:.3f}")

    tau = (sum(all_accepts) + len(all_accepts)) / len(all_accepts) if all_accepts else 0
    tps = total_tokens / total_time if total_time > 0 else 0

    return {
        'total_steps': total_steps,
        'vmiss_steps': vmiss_steps,
        'vmiss_ratio': vmiss_steps / total_steps if total_steps > 0 else 0,
        'tau': tau,
        'tps': tps,
        'total_tokens': total_tokens,
        'n_questions': len(questions),
    }


def main():
    parser = argparse.ArgumentParser(description="Step-level V_miss verification via eagenerate trace")
    parser.add_argument('--model', type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument('--datasets', type=str, nargs='+', default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()))
    parser.add_argument('--max-questions', type=int, default=50)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    model_cfg = MODELS[args.model]
    device = f"cuda:{args.gpu}"

    print(f"\n{'='*70}")
    print(f"  {args.model}: eagenerate Step-level V_miss")
    print(f"{'='*70}")

    model = EaModel.from_pretrained(
        base_model_path=model_cfg['base'],
        ea_model_path=model_cfg['eagle3'],
        total_token=60, depth=7, top_k=10,
        torch_dtype=dtype, low_cpu_mem_usage=True,
        device_map=device, use_eagle3=True,
    )
    model.eval()
    tokenizer = model.get_tokenizer()

    ea = model.ea_layer
    t2d_mask = ea.t2d.bool()
    n_freq = t2d_mask.sum().item()
    n_vmiss = (~t2d_mask).sum().item()
    print(f"  Vocab: {t2d_mask.shape[0]}, Freq: {n_freq}, V_miss: {n_vmiss}")
    ea.init_tree()

    results = {}
    for dataset_name in args.datasets:
        dataset_path = DATASETS[dataset_name]
        print(f"\n  --- {dataset_name} ---")
        questions = load_questions(dataset_path, args.max_questions)
        print(f"  Loaded {len(questions)} questions")
        r = eval_dataset(model, tokenizer, questions, dataset_name,
                         is_llama=model_cfg['is_llama'], max_new_tokens=args.max_new_tokens, device=device)
        results[dataset_name] = r
        print(f"  V_miss: {r['vmiss_ratio']*100:.1f}%, τ={r['tau']:.3f}, tok/s={r['tps']:.1f}")

    del model
    torch.cuda.empty_cache()

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY: {args.model} Step-level V_miss")
    print(f"{'='*70}")
    print(f"{'Dataset':<12} {'V_miss%':>9} {'τ':>8} {'tok/s':>8}")
    print("-" * 40)
    for name in args.datasets:
        r = results[name]
        print(f"{name:<12} {r['vmiss_ratio']*100:>8.1f}% {r['tau']:>8.3f} {r['tps']:>8.1f}")

    # Save
    if args.output:
        out_path = args.output
    else:
        out_path = os.path.join(BASE_DIR, 'results', f'vmiss_step_level_{args.model}.json')
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'model': args.model, 'results': results}, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved to: {out_path}")


if __name__ == '__main__':
    main()
