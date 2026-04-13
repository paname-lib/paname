export CUDA_VISIBLE_DEVICES=0
export HF_HUB_CACHE=~/home/Projects/PANAME/tmp_hf_cache
export HF_HUB_OFFLINE=0

~/home/Toolbox/vllm-server/.venv/bin/vllm serve peren-gouv/gpt2-finetuned-imdb-overfit \
    --tokenizer gpt2 \
    --port 8098 \
    --gpu-memory-utilization 0.4