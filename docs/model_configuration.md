# Model configuration

Models are defined in `config/models.yaml` and built by `agents/model_factory.py`. To choose one, use any of:

- `--model NAME` on the CLI;
- the UI's model dropdown;
- `AGENT_MODEL=NAME` in `.env`.

`python main.py --list-providers` shows which models are ready. For local servers it pings `{api_base}/models` and
checks that the model exists. For cloud models it checks the keys and packages.

| Name | Provider | Model | Needs |
|---|---|---|---|
| `ollama-qwen3.5-research` (default) | Ollama, OpenAI-compatible API | your custom `qwen3.5-research` | Ollama running |
| `ollama-qwen3.5-9b` | Ollama | `qwen3.5:9b` | Ollama |
| `ollama-qwen2.5-coder-14b` | Ollama | `qwen2.5-coder:14b` | Ollama |
| `hf-qwen2.5-coder-32b` | HF Inference Providers (`InferenceClientModel`) | `Qwen/Qwen2.5-Coder-32B-Instruct`, the model of the original Space | `HF_TOKEN` |
| `vllm-local` | vLLM OpenAI server | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` | a running vLLM (Linux/WSL) |
| `lmstudio-local` | any OpenAI-compatible server (LM Studio, llama.cpp `llama-server`) | whatever is loaded | the server |
| `openai-gpt` | OpenAI | `gpt-5-mini` | `OPENAI_API_KEY` |
| `anthropic-claude` | Anthropic through LiteLLM | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY`, `pip install litellm` |
| `gemini-flash` | Gemini OpenAI-compatible endpoint | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| `transformers-local` | in-process transformers | `Qwen/Qwen2.5-Coder-3B-Instruct` | `pip install -e ".[local-models]"` and a CUDA PyTorch; downloads weights on first use, so only when you choose it |

Anthropic goes through LiteLLM and not through Anthropic's OpenAI-compatible endpoint, because Anthropic documents
that endpoint as a compatibility layer, not as the recommended production API.

To add a model, copy an entry:

```yaml
models:
  my-model:
    provider: openai_compatible        # ollama | vllm | openai_compatible | hf_inference | openai | anthropic | gemini | transformers
    model_id: name-the-server-knows
    api_base: http://127.0.0.1:8000/v1
    api_key_env: MY_SERVER_KEY         # optional
    temperature: 0.2
    max_tokens: 4096
    description: What it is for.
```

## On a 16 GB GPU (RTX 4060 Ti 16 GB)

A CodeAgent needs a model that writes correct Python and follows the `Thought / <code>` format. Coder and
instruction-tuned models from about 7B parameters up do this reasonably well. Rough VRAM needs for 4-bit (Q4_K_M)
weights, plus a KV cache for an 8–16k context:

| Model size | VRAM (Q4, 8k context) | Fits 16 GB? |
|---|---|---|
| 7–9B | 6–8 GB | yes, with room for a vision model or long context |
| 14B | 10–12 GB | yes |
| 24–32B | 18–22 GB | no; it spills into system RAM and gets very slow |

What this machine already has: `qwen3.5-research`, `qwen3.5:9b` and `qwen2.5-coder:14b` in Ollama (models under
`E:\Ollama\models`).

**Ollama** (Windows or Linux) is the simplest option:

```powershell
ollama pull qwen2.5-coder:14b                    # you run this yourself; nothing downloads automatically
$env:OLLAMA_CONTEXT_LENGTH = "16384"             # longer context for tool outputs (uses more VRAM)
ollama serve
```

Agent steps include long tool outputs. If answers get cut off or the model forgets the task, raise the context
length, or lower `max_output_chars` for the tools.

**vLLM** (Linux or WSL2) gives faster batched serving of AWQ or GPTQ models:

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --max-model-len 16384 --gpu-memory-utilization 0.90
```

**llama.cpp** runs any GGUF file:

```bash
llama-server -m qwen2.5-coder-14b-instruct-q4_k_m.gguf -c 16384 -ngl 99 --port 8080
```

Then point `lmstudio-local` (or a copy of it) at `http://127.0.0.1:8080/v1`.

## PyTorch and CUDA

This project's venv does **not** install PyTorch. The ML tools that need it (`count_model_parameters` for `.pt`
files, `inspect_pytorch_environment`) say so instead of failing. `inspect_gpu` uses `nvidia-smi` and works without
torch. The parent project's venv has a CPU-only torch 2.15, which is left untouched.

The driver on this machine (610.88) supports CUDA up to 13.3. To add a CUDA build to **this** venv only, pick the
command for your CUDA version at https://pytorch.org/get-started/locally/. For example:

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python main.py --test-tool inspect_pytorch_environment
```

These commands were not run as part of this project, because the brief said to keep the existing torch setup.
