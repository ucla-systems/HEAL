#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dense FP16 checkpoint holding exactly the weights the vLLM W4A16 (Marlin) kernel multiplies with.

Each quantized linear layer is applied (quant_method.apply, bias=None) to identity rows in FP16: Marlin
dequantizes to FP16 and accumulates in FP32, so I @ W^T returns the kernel's effective FP16 weights exactly,
for any format (AWQ, GPTQ with act-order g_idx, compressed-tensors). Fused vLLM layers (qkv_proj,
gate_up_proj) are split back to HF names by output_partition_sizes. All non-quantized tensors are copied
from the checkpoint and cast to FP16, as vLLM does for the W4A16 run (dtype=float16).
usage: densify.py <quant_dir> <out_dir>
"""
import glob, json, os, shutil, sys, time
from pathlib import Path

QSUFFIX = ('.qweight', '.qzeros', '.scales', '.g_idx', '.weight_packed', '.weight_scale', '.weight_zero_point',
           '.weight_shape', '.weight_g_idx')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def extract(model):
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    out, kinds = {}, {}
    for name, m in model.named_modules():
        if not isinstance(m, LinearBase) or isinstance(m.quant_method, UnquantizedLinearMethod):
            continue
        n_in = m.input_size
        sizes = list(getattr(m, 'output_partition_sizes', None) or [m.output_size])
        W = torch.empty(sum(sizes), n_in, dtype=torch.float16)
        dev = next(m.parameters()).device
        for r0 in range(0, n_in, 4096):
            r1 = min(n_in, r0 + 4096)
            x = torch.zeros(r1 - r0, n_in, dtype=torch.float16, device=dev)
            x[torch.arange(r1 - r0, device=dev), torch.arange(r0, r1, device=dev)] = 1
            y = m.quant_method.apply(m, x, bias=None)
            assert y.dtype == torch.float16 and y.shape == (r1 - r0, sum(sizes)), (name, y.shape, y.dtype)
            W[:, r0:r1] = y.t().cpu()
        out[name] = (W, sizes)
        kinds[type(m.quant_method).__name__] = kinds.get(type(m.quant_method).__name__, 0) + 1
    return out, kinds


def hf_names(name, sizes):
    if name.endswith('.qkv_proj'):
        b = name[:-len('qkv_proj')]
        return [b + 'q_proj.weight', b + 'k_proj.weight', b + 'v_proj.weight']
    if name.endswith('.gate_up_proj'):
        b = name[:-len('gate_up_proj')]
        return [b + 'gate_proj.weight', b + 'up_proj.weight']
    assert len(sizes) == 1, name
    return [name + '.weight']


def main():
    global QDIR, OUT, torch, safe_open, save_file
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("quant_dir")
    p.add_argument("out_dir")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--tokenizer-revision")
    a = p.parse_args()
    QDIR, OUT = a.quant_dir, a.out_dir
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    os.environ['VLLM_VERSION_NAME'] = 'VLLM_ORIGINAL'
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    t0 = time.time()
    from vllm import LLM
    llm = LLM(model=QDIR, dtype='float16', max_model_len=2048, enforce_eager=True, gpu_memory_utilization=0.5,
              seed=0, trust_remote_code=True, attention_backend='TRITON_ATTN',
              tokenizer=a.tokenizer, tokenizer_revision=a.tokenizer_revision)
    res = llm.apply_model(extract)
    res = res[0] if isinstance(res, list) else res
    layers, kinds = res
    print('quant methods:', kinds, 'layers', len(layers), f'{time.time() - t0:.0f}s', flush=True)
    tensors = {}
    for name, (W, sizes) in layers.items():
        parts = torch.split(W, sizes, dim=0)
        for hn, p in zip(hf_names(name, sizes), parts):
            tensors[hn] = p.contiguous()
    qbase = set()
    for f in sorted(glob.glob(f'{QDIR}/*.safetensors')):
        with safe_open(f, 'pt') as sf:
            for k in sf.keys():
                if k.endswith(QSUFFIX):
                    qbase.add(k.rsplit('.', 1)[0] + '.weight')
                    continue
                if k in tensors:
                    raise RuntimeError(f'duplicate {k}')
                t = sf.get_tensor(k)
                tensors[k] = t.to(torch.float16) if t.is_floating_point() else t
    missing = sorted(qbase - set(tensors))
    extra = sorted(k for k in tensors if k.endswith('_proj.weight') and k not in qbase and 'lm_head' not in k)
    if missing or extra:
        raise RuntimeError(f'name mismatch: missing {missing[:5]} extra {extra[:5]}')
    os.makedirs(OUT, exist_ok=True)
    shard, size, idx, n = {}, 0, {}, 0
    keys = sorted(tensors)
    def flush():
        nonlocal shard, size, n
        if shard:
            n += 1
            fn = f'model-{n:05d}.safetensors'
            save_file(shard, f'{OUT}/{fn}', metadata={'format': 'pt'})
            for k in shard:
                idx[k] = fn
            shard, size = {}, 0
    for k in keys:
        shard[k] = tensors[k]; size += tensors[k].numel() * tensors[k].element_size()
        if size > 5e9:
            flush()
    flush()
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    write_json(Path(OUT) / 'model.safetensors.index.json', {'metadata': {'total_size': total}, 'weight_map': idx})
    cfg = json.loads((Path(QDIR) / 'config.json').read_text())
    cfg.pop('quantization_config')
    cfg['torch_dtype'] = 'float16'
    write_json(Path(OUT) / 'config.json', cfg)
    for f in glob.glob(f'{QDIR}/*'):
        b = os.path.basename(f)
        if b.endswith(('.safetensors', '.bin')) or b in ('config.json', 'model.safetensors.index.json', 'quantize_config.json', 'recipe.yaml') or os.path.isdir(f):
            continue
        shutil.copy(f, f'{OUT}/{b}')
    print('DENSIFY_OK', OUT, len(tensors), f'{total / 1e9:.1f} GB', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
