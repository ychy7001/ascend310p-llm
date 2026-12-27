# SPDX-License-Identifier: Apache-2.0
"""Single-process Eco W4 K0 on the pinned 310P3 image. One profile per process."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import sys

LIMITS = {'w4-long': (81920, 2048), 'w4-extended': (98304, 512)}
PROFILE = Path(__file__).with_name('profile').read_text().strip()
INPUT, OUTPUT = LIMITS[PROFILE]


def validate(n, budget):
    if not (1 <= n <= INPUT and 1 <= budget <= OUTPUT):
        raise ValueError(f'{PROFILE}: input 1..{INPUT}, output 1..{OUTPUT}')


@contextmanager
def open_window():
    import torch_npu
    from qwen4.engine_config import offline_engine
    with offline_engine('/source', '/banks', capacity=INPUT+OUTPUT, max_seqs=1, mtp=0,
                        kv_int8=False, metrics=True, eco='/eco', extension='/opt/int4/qwen36_int4_custom.so',
                        group_w4_prefill=True, w4_expand_dir='/kit/w4-expand/lib', w4_cache_layers=0,
                        prefill_scale_dir='/kit/w8-scale/lib', prefill_swiglu_dir='/kit/w8-scale/lib',
                        reuse_input_scale=True, prefill_gdn_dir='/kit/gdn-vector/lib', whole_wy=True,
                        align_hc_inject=True, join_hc_inject=True, prefill_hc_dir='/kit/prefill-hc/lib',
                        qsa_prefill_dir='/kit/qsa-prefill/lib', prefill_merge_dir='/kit/moe-merge/lib',
                        worker_cls='window_worker.WindowWorker') as engine:
        yield engine


def generate(engine, ids, budget):
    from vllm import SamplingParams
    from qwen4.engine_config import STOP_IDS
    validate(len(ids), budget)
    engine.collective_rpc('prepare_window')
    params = SamplingParams(temperature=0, max_tokens=budget, stop_token_ids=list(STOP_IDS))
    reply, = engine.generate([dict(prompt_token_ids=ids)], params, use_tqdm=False)
    item, = reply.outputs
    if (not reply.finished or reply.metrics.is_corrupted or reply.metrics.num_preemptions
            or list(reply.prompt_token_ids) != ids or item.finish_reason not in ('stop','length')):
        raise RuntimeError('incomplete or changed request')
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-tokens', default=64, type=int)
    args = parser.parse_args()
    validate(1, args.max_tokens)
    prompt = sys.stdin.read()
    if not prompt.strip():
        parser.error('expected text on stdin')
    with open_window() as engine:
        ids = list(engine.get_tokenizer().apply_chat_template(
            [dict(role='user', content=prompt)], add_generation_prompt=True,
            reasoning_effort='off', tokenize=True, return_dict=False))
        item, = generate(engine, ids, args.max_tokens).outputs
        print(item.text)
        print('finish:', item.finish_reason, file=sys.stderr)


if __name__ == '__main__':
    main()
