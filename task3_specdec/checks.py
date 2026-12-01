from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

from common.utils import env_info, load_yaml, repo_path, save_json, source_revisions
from task3_specdec.models import chat_ids, eos_ids, load_model, load_tokenizer, test_set
from task3_specdec.sampler import HFStepper, speculative

#real-model checks before any timing (step 1, second half) ->
#  tokenizers  the draft and target tokenizers give the same ids, chat-template text and template ids on a fixed set
#              (all 120 test prompts and 20 training prompts), and both models share the full vocabulary
#  split       prefill of a prompt in one pass vs in two pieces through the cache -> same next-token logits
#  cache       after exact speculative generation (with rejections and rollbacks), one full target forward over the
#              produced sequence reproduces the target log-probabilities the sampler used for every committed token


@torch.no_grad()
def split_prefill(model, ids):
    dev = next(model.parameters()).device
    full = model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float()
    st = HFStepper(model)
    cut = len(ids) // 2
    st.feed(ids[:cut], keep=1)
    split = torch.log(st.feed(ids[cut:], keep=1)[-1])
    return float((torch.log_softmax(full, -1) - split).abs().max())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'sampler_checks'
    out.mkdir(parents=True, exist_ok=True)
    tok_t = load_tokenizer(cfg)
    tok_d = AutoTokenizer.from_pretrained(cfg['draft'], revision=source_revisions()[cfg['draft_rev_key']])
    prompts = test_set(cfg)
    from task3_specdec.models import train_pool
    texts = [p['text'] for p in prompts] + [p['text'] for p in train_pool(cfg)[::40]]
    res = {'n_prompts': len(texts),
           'ids_equal': all(tok_t(t)['input_ids'] == tok_d(t)['input_ids'] for t in texts),
           'chat_text_equal': all(tok_t.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True)
                                  == tok_d.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True) for t in texts),
           'chat_ids_equal': all(chat_ids(tok_t, t) == chat_ids(tok_d, t) for t in texts),
           'example_chat_text': tok_t.apply_chat_template([{'role': 'user', 'content': prompts[0]['text']}], tokenize=False,
                                                          add_generation_prompt=True)}
    target, draft = load_model(cfg, 'target'), load_model(cfg, 'draft')
    res['vocab'] = {'target_config': target.config.vocab_size, 'draft_config': draft.config.vocab_size,
                    'target_lm_head_rows': target.lm_head.weight.shape[0], 'draft_lm_head_rows': draft.lm_head.weight.shape[0],
                    'tokenizer_len': len(tok_t)}
    assert res['vocab']['target_lm_head_rows'] == res['vocab']['draft_lm_head_rows'], 'different output vocabularies'
    eos = set(eos_ids(tok_t, target))
    res['eos_ids'] = sorted(eos)
    rows = []
    for p in prompts[:cfg['check_prompts']]:
        ids = chat_ids(tok_t, p['text'])
        r = {'id': p['id'], 'prompt_tokens': len(ids), 'split_prefill_target_max_abs_logprob': split_prefill(target, ids),
             'split_prefill_draft_max_abs_logprob': split_prefill(draft, ids)}
        gen = torch.Generator(device='cuda').manual_seed(cfg['seed'])
        new, st = speculative(HFStepper(target), HFStepper(draft), ids, 4, cfg['bank_cap'], eos, gen, record=True)
        full = target(input_ids=torch.tensor([ids + new], device='cuda')).logits[0, len(ids) - 1:len(ids) + len(new) - 1].float()
        lp_full = torch.log_softmax(full, -1).gather(-1, torch.tensor(new, device='cuda')[:, None]).squeeze(-1)
        lp_used = torch.tensor(st['logp_target'], device='cuda')
        r.update({'generated': len(new), 'rounds': st['rounds'], 'rejections': st['rounds'] - st['full_accept_rounds'],
                  'cache_consistency_max_abs_logprob': float((lp_full - lp_used).abs().max()),
                  'eos_last': bool(new and new[-1] in eos), 'no_token_after_eos': not any(t in eos for t in new[:-1])})
        rows.append(r)
        print('[checks]', r, flush=True)
    res['per_prompt'] = rows
    res['env'] = env_info()
    save_json(out / 'real_model_checks.json', res)
    print('[checks] tokenizers', {k: res[k] for k in ('ids_equal', 'chat_text_equal', 'chat_ids_equal')})


if __name__ == '__main__':
    main()
