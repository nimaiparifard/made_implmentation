"""Download the weights of the LLMs that are not in local_models/ yet (needs internet, no GPU).  Skips every LLM whose folder already has weights.
python -m made_research.multi_llm.prepare_models [--llms qwen2.5_1.5B tinyllama_1.1B]
The training code loads only from local_models/<name> (train_llm/peft_model.get_model_path), so this step is required once per LLM.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from made_research.multi_llm.common import ROOT  # noqa: E402

NEW = ['qwen2.5_1.5B', 'tinyllama_1.1B', 'smollm2_1.7B', 'gemma2_2B']   # gemma-2 is gated on the Hub: accept its license and `huggingface-cli login` first

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--llms', nargs='+', default=NEW)
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    for m in a.llms:
        d = os.path.join(ROOT, 'local_models', m)
        if os.path.isdir(d) and any(f.endswith(('.safetensors', '.bin')) for f in os.listdir(d)):
            print(f'{m}: already in {d}')
            continue
        repo = json.load(open(os.path.join(ROOT, 'configs', 'llm_configs', f'{m}.json')))['llm']['hf_repo_id']
        try:
            files = HfApi().list_repo_files(repo)
        except Exception as ex:                      # gated / offline: report and go on with the next LLM
            print(f'{m}: CANNOT LIST {repo}: {type(ex).__name__}: {str(ex)[:120]}')
            continue
        st = any(f.endswith('.safetensors') for f in files)
        ignore = ['*.onnx', '*.gguf', '*.h5', '*.msgpack', 'original/*', '*.pth'] + (['*.bin'] if st else [])
        print(f'{m}: downloading {repo} -> {d}  (safetensors={st})', flush=True)
        snapshot_download(repo_id=repo, local_dir=d, ignore_patterns=ignore)
        print(f'{m}: done', flush=True)
