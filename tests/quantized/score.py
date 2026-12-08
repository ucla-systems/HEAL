#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Flip rate (vs the combo's own FP32 LayerCast reference) + accuracy (vs MedQA gold) per combo x mode,
on MedQA-200 (positions 0-199) and on the full 1273 test set (only when every chunk is complete).
Flip: answer differs from the FP32 answer; F (parse failure / max length) is an answer, F/F = agreement.
usage: score.py <runs_dir> <mse_dir> <out_json>"""
import json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_identity import tokenizer_kwargs
CHECKPOINTS = json.loads((HERE / 'checkpoints.json').read_text())
# Verbatim from tests/flip-rate-analysis/run.py (MedQA parser; F = max length or parse failure).
FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*[:\uFF1A\-]?\s*(?:is\s*)?[\(\[]?\s*([ABCD])\b", re.IGNORECASE)
ANSWER_LINE_RE = re.compile(r"^(?:answer\s*[:\uFF1A\-]?\s*)?[\(\[]?\s*([ABCD])\s*[\)\].,;!\s]*$", re.IGNORECASE)


def parse_answer_text(text, finish_reason, token_count, max_new_tokens=4096):
    finish = str(finish_reason or "").strip().lower()
    if finish in {"length", "max_length", "max_tokens"} or token_count >= max_new_tokens:
        return "F", True
    m = list(FINAL_ANSWER_RE.finditer(text))
    if m:
        return m[-1].group(1).upper(), False
    for line in reversed([l.strip() for l in text.splitlines() if l.strip()]):
        mm = ANSWER_LINE_RE.match(line)
        if mm:
            return mm.group(1).upper(), False
    return "F", False


_TOK = {}
def tokenizer(config):
    path = config.get('tokenizer_id') or CHECKPOINTS[config['model_label']]['base_model']
    kwargs = tokenizer_kwargs(path, {'tokenizer_revision': config.get('tokenizer_revision')})
    key = (path, kwargs.get('revision'))
    if key not in _TOK:
        from transformers import AutoTokenizer
        _TOK[key] = AutoTokenizer.from_pretrained(path, trust_remote_code=True, **kwargs)
    return _TOK[key]


def parsed_rows(chunk):
    cache = chunk / 'output/answers_parsed.jsonl'
    cfg = json.load(open(chunk / 'worker_config.json'))
    tok = tokenizer(cfg)
    rows = []
    for l in open(chunk / 'output/generated_tokens.jsonl'):
        r = json.loads(l)
        ids = [int(t) for t in r['generated_token_ids']]
        try:
            text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            text = tok.decode(ids, skip_special_tokens=False)
        a, hit = parse_answer_text(text, r.get('finish_reason'), len(ids), cfg['max_new_tokens'])
        rows.append({'doc_id': r['doc_id'], 'answer': a, 'hit_max_length': hit, 'generated_token_count': len(ids)})
    cache.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    return rows

def answers(combo, kind):
    out, complete = {}, True
    for d in sorted((R / combo / kind).glob('chunk_*')):
        g = d / 'output/generated_tokens.jsonl'
        cfg = json.load(open(d / 'worker_config.json'))
        if not (d / 'output/worker_result.json').exists():
            complete = False; continue
        recs = {json.loads(l)['doc_id']: json.loads(l) for l in open(d / 'prompt_records.jsonl')}
        for r in parsed_rows(d):
            p = recs[r['doc_id']]
            out[r['doc_id']] = {'answer': r.get('answer') or 'F', 'target': p['target'], 'pos': p['subset_pos'],
                                'hit_max': bool(r.get('hit_max_length')), 'ntok': r.get('generated_token_count')}
    return out, complete

def main():
    global R, M, OUT
    R, M, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {}
    for cdir in sorted(p for p in R.iterdir() if p.is_dir()):
        combo = cdir.name
        ref, ref_ok = answers(combo, 'fp32')
        row = {}
        for kind in ('fp32', 'w4a16', 'healfull'):
            a, ok = answers(combo, kind)
            for scope, n in (('medqa200', 200), ('test1273', 1273)):
                docs = [d for d in a if a[d]['pos'] < n and d in ref]
                if len(docs) != n or (scope == 'test1273' and not (ok and ref_ok)):
                    row[f'{kind}_{scope}'] = {'status': f'pending ({len(docs)}/{n})'}; continue
                flips = sum(a[d]['answer'] != ref[d]['answer'] for d in docs)
                acc = sum(a[d]['answer'] == a[d]['target'] for d in docs)
                row[f'{kind}_{scope}'] = {'n': n, 'flips': flips, 'flip_rate_pct': 100 * flips / n,
                                           'accuracy_pct': 100 * acc / n, 'F': sum(a[d]['answer'] == 'F' for d in docs),
                                           'mean_gen_tokens': sum(a[d]['ntok'] or 0 for d in docs) / n}
        for kind in ('w4a16', 'healfull'):
            f = M / combo / kind / 'metrics.json'
            if f.exists():
                m = json.load(open(f))['metrics']
                row[f'{kind}_mse'] = {k: m.get(k) for k in ('mse', 'rows', 'elements', 'docs') if k in m} or m
        res[combo] = row
    OUT.write_text(json.dumps(res, indent=1) + '\n')
    for c, row in res.items():
        print(c)
        for k, v in row.items():
            print('  ', k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
