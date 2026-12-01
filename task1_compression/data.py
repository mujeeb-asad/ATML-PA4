from __future__ import annotations

import re

import torch

from common.utils import read_jsonl_gz, repo_path

#the supplied task 1 data -> c4 calibration / development token windows, the two fixed perplexity window sets, and
#hellaswag in lm-evaluation-harness's zero-shot format (hellaswag task version 1.0)


def _file(cfg, key):
    return repo_path(cfg['data_dir']) / cfg[key]


def token_block(cfg, which):
    #which = 'calibration' (128 x 512) or 'development' (32 x 512) -> LongTensor [n, 512] in manifest order
    rows = read_jsonl_gz(_file(cfg, f'{which}_file'))
    limit = cfg.get(f'limit_{which}')
    rows = rows[:limit] if limit else rows
    ids = torch.tensor([r['token_ids'] for r in rows], dtype=torch.long)
    assert ids.shape[1] == 512
    return ids, [r['source_row'] for r in rows]


def ppl_windows(cfg, suite):
    #each window -> token_ids (the window's tokens, up to 512) and the scored target offsets [1, n + 1): the first
    #token of every window is context only and every later token is scored once. windows never share state
    rows = read_jsonl_gz(repo_path(cfg['data_dir']) / cfg['ppl_suites'][suite])
    limit = cfg.get('limit_windows')
    rows = rows[:limit] if limit else rows
    for r in rows:
        assert r['score_target_offsets'] == [1, len(r['token_ids'])] and r['scored_tokens'] == len(r['token_ids']) - 1
    return rows


def hs_preprocess(text):
    #lm-evaluation-harness hellaswag utils.preprocess -> strip, wikihow '[title]' markers to '. ', drop other
    #bracketed tags, collapse double spaces
    text = text.strip()
    text = text.replace(' [title]', '. ')
    text = re.sub('\\[.*?\\]', '', text)
    text = text.replace('  ', ' ')
    return text


def hellaswag_docs(cfg, n=None):
    #lm-eval's process_docs -> query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()),
    #choices = preprocessed endings, gold = int(label). n -> only the first n (512 = the diagnostic subset)
    rows = read_jsonl_gz(_file(cfg, 'hellaswag_file'))
    rows = sorted(rows, key=lambda r: r['order'])
    limit = cfg.get('limit_hellaswag')
    n = min(n or len(rows), limit or len(rows))
    docs = []
    for r in rows[:n]:
        ex = r['example']
        ctx = ex['ctx_a'] + ' ' + ex['ctx_b'].capitalize()
        docs.append({'order': r['order'], 'source_row_index': r['source_row_index'], 'ind': ex.get('ind'),
                     'query': hs_preprocess(ex['activity_label'] + ': ' + ctx),
                     'choices': [hs_preprocess(e) for e in ex['endings']], 'gold': int(ex['label'])})
    return docs


def encode_pair(tokenizer, context, continuation):
    #lm-eval's HFLM._encode_pair -> trailing context spaces move into the continuation, then the continuation tokens
    #are whatever the whole string adds after the context tokens. no special tokens (qwen has no bos)
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tokenizer(context + continuation, add_special_tokens=False)['input_ids']
    ctx = tokenizer(context, add_special_tokens=False)['input_ids']
    return ctx, whole[len(ctx):]


def hellaswag_requests(tokenizer, docs):
    #four (context, ' ' + ending) pairs per document, target delimiter ' ' as in the lm-eval task yaml
    reqs = []
    for d in docs:
        for j, choice in enumerate(d['choices']):
            ctx, cont = encode_pair(tokenizer, d['query'], ' ' + choice)
            reqs.append({'order': d['order'], 'choice': j, 'ids': ctx + cont, 'start': len(ctx), 'cont_tokens': len(cont)})
    return reqs
