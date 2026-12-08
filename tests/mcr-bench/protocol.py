#!/usr/bin/env python3
"""Prepare the paper MCR answer reference and rebuild its H100 generation hidden."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
PROTOCOL = 'mcr-paper-h100-mixed-v1'
MODELS = {
    'Qwen-Qwen3-8B': 'Qwen/Qwen3-8B',
    'Qwen-Qwen3-14B': 'Qwen/Qwen3-14B',
    'Qwen-Qwen3-32B': 'Qwen/Qwen3-32B',
    'meta-llama-Llama-3.1-8B-Instruct': 'meta-llama/Llama-3.1-8B-Instruct',
    'deepseek-ai-DeepSeek-R1-Distill-Qwen-14B': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
}
ALIASES = dict(zip(('qwen3-8b', 'qwen3-14b', 'qwen3-32b', 'llama-3.1-8b-instruct',
                    'deepseek-r1-distill-qwen-14b'), MODELS))


def load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                            for row in rows), encoding='utf-8')


def label_for(value):
    return ALIASES.get(value, value.replace('/', '-'))


def reconstruct(data=DATA):
    """Use H100 on disputed questions and the unanimous answer elsewhere."""
    source = load(data / 'reference_inputs.json.gz')
    result = {}
    for label, model in source['models'].items():
        if model['reference_kind'] == 'full-h100':
            result[label] = model['full_h100_answers']
        else:
            evidence = model['observed_answer_sets']
            candidates = {i for i, answers in enumerate(evidence) if len(set(answers)) > 1}
            h100 = {int(key): value for key, value in model['h100_candidate_answers'].items()}
            result[label] = [h100[i] if i in candidates else answers[0]
                             for i, answers in enumerate(evidence)]
    return source, result


def prepare_prompts(output, models):
    source, answers = reconstruct()
    for label in models:
        info = source['models'][label]
        rows = []
        for i, item in enumerate(read_rows(DATA / info['prompt_file'])):
            row = dict(item)
            row.update(doc_id=i, generated_token_ids=[], generated_token_count=0, finish_reason='stop',
                       paper_reference_protocol=PROTOCOL, paper_reference_model=label,
                       paper_reference_answer=answers[label][i])
            rows.append(row)
        write_rows(output / label / 'generated_tokens.jsonl', rows)
        write(output / label / 'paper_reference.json', {
            'protocol': PROTOCOL, 'model': MODELS[label], 'questions': len(rows),
            'model_revision': info['model_revision'], 'tokenizer_revision': info['tokenizer_revision'],
        })


def paper_answer_for_row(row):
    answer = row['paper_reference_answer']
    return {'answer': answer, 'parse_status': 'parse_failed' if answer == 'F' else 'parsed',
            'parse_source': 'frozen-paper-reference', 'hit_max_length': False, 'text_tail': ''}


def align_generation_tokens(label, directory):
    """MSE must compare the original generation trajectory, not a new continuation."""
    info = load(DATA / 'mse_reference.json')['models'][label]
    expected = read_rows(DATA / info['tokens_file'])
    actual = read_rows(directory / 'generated_tokens.jsonl')
    if len(expected) != len(actual):
        raise ValueError('The MSE reference needs the original 100 generated continuations')
    for old, new in zip(expected, actual):
        for field in ('id', 'prompt_token_ids', 'generated_token_ids', 'finish_reason'):
            if old[field] != new[field]:
                raise ValueError(f'MSE reference {field} differs at {old["subset_pos"]}; '
                                 'this continuation defines a different measurement')


def rebuild_hidden(output, models, dry_run=False):
    source = load(DATA / 'mse_reference.json')
    for label in models:
        info = source['models'][label]
        directory = output / label
        prompts = directory / 'fixed_prompt_records.jsonl'
        config = dict(info['worker_settings'])
        mode = {'mode_dir': str(directory), 'setting': 'layercast_fp32_generate',
                'attention_backend': 'TRITON_ATTN', 'dtype': 'float32', 'tf32': False,
                'version': 'VLLM_LAYERCAST', 'name': 'reference_layercast_fp32_generate',
                'significand_bits': None, 'heal_mode': None}
        config.update(model_id=MODELS[label], model_label=label,
                      model_revision=info['model_revision'], tokenizer_revision=info['tokenizer_revision'],
                      mode=mode, fixed_prompt_records=str(prompts), output_dir=str(directory),
                      generated_path=str(directory / 'generated_tokens.jsonl'),
                      replay_manifest_path=str(directory / 'replay_manifest.jsonl'),
                      replay_positions_path=str(directory / 'replay_positions.csv'),
                      result_path=str(directory / 'worker_result.json'), subset_file=str(prompts),
                      limit=100, resume=False, save_generation_hidden=True)
        config_path = directory / 'rebuild_worker_config.json'
        command = [sys.executable, str(ROOT / 'tests/final-hidden-mse/run.py'), '--worker', 'generate',
                   '--config', str(config_path)]
        print(' '.join(command), flush=True)
        if dry_run:
            continue
        write_rows(prompts, read_rows(DATA / info['tokens_file']))
        write(config_path, config)
        helper = str(ROOT / 'scripts/vllm_incremental_build.sh')
        subprocess.run(['bash', helper, 'prepare-version', 'VLLM_LAYERCAST'], cwd=ROOT, check=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True,
                           env=dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING='0'))
            align_generation_tokens(label, directory)
        finally:
            subprocess.run(['bash', helper, 'revert-version'], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('prepare-prompts', 'rebuild-hidden'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/mcr-paper-reference')
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    models = [label_for(model) for model in args.models]
    if args.task == 'prepare-prompts':
        prepare_prompts(args.output_dir, models)
    else:
        rebuild_hidden(args.output_dir, models, args.dry_run)


if __name__ == '__main__':
    main()
