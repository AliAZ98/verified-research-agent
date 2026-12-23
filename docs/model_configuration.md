# Model configuration

Models are defined in `config/models.yaml` and built by `agents/model_factory.py`. To choose one, use any of:

- `--model NAME` on the CLI;
- the UI's model dropdown;
- `AGENT_MODEL=NAME` in `.env`.

`python main.py --list-providers` shows which models are ready. For local servers it pings `{api_base}/models` and
checks that the model exists. For cloud models it checks the keys and packages.

| Name | Provider | Model | Needs |
|---|---|---|---|
| `ollama-qwen3.5-9b` (default) | Ollama, OpenAI-compatible API | `qwen3.5:9b` | Ollama running, `ollama pull qwen3.5:9b` |
| `ollama-qwen3.5-research` | Ollama | your own `qwen3.5-research` | a model you create with a Modelfile |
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
    context_length: 16384              # optional: tokens one request may use, prompt and reply together
    final_reasoning_effort: none       # optional: sent only with the final answer at the step limit
    description: What it is for.
```

- `context_length` lets the agent keep its requests inside the context window. When a request would be too long, it
  shortens older tool output in what it sends (search lists first, pages it read last, source ids kept) and never drops
  the system prompt or your question. For Ollama this is only the fallback: once the model is loaded, the agent uses the
  value that the server reports. Without the key nothing is shortened, as for the cloud models.
- For a local model with a known context, a reply may use at most a quarter of the context (up to 8192 tokens), also when
  `max_tokens` is higher, because a longer reply would not fit. Cloud models keep their `max_tokens`.
- `final_reasoning_effort` is for models that reason in hidden text. That text counts as output and can use up the whole
  final answer. Leave the key out for servers that do not know the `reasoning_effort` parameter.

## The claim check

With a local model, the verifier asks one short extra question per answer: is each cited source about the subject of the
claim? It takes about 0 to 2 seconds, more when the model has to be loaded, and 30 seconds at most per request. The
findings are notes below the answer. `claim_check: send_back` in `config/agents.yaml` lets the agent rewrite its answer,
which adds about 15 to 25 seconds; `claim_check: off` switches off this question and the comparison of numbers.

The question is never sent to a paid service. "Local" means the providers `ollama`, `vllm` and `openai_compatible` with an
address on this computer or in your network; `transformers` and Ollama's cloud models are left out.

## On a 16 GB GPU (RTX 4060 Ti 16 GB)

A CodeAgent needs a model that writes correct Python and follows the `Thought / <code>` format. Coder and
instruction-tuned models from about 7B parameters up do this reasonably well. Rough VRAM needs for 4-bit (Q4_K_M)
weights, plus a KV cache for an 8–16k context:

| Model size | VRAM (Q4, 8k context) | Fits 16 GB? |
|---|---|---|
| 7–9B | 6–8 GB | yes, with room for a vision model or long context |
| 14B | 10–12 GB | yes |
| 24–32B | 18–22 GB | no; it spills into system RAM and gets very slow |

**Ollama** (Windows or Linux) is the simplest option:

```powershell
ollama pull qwen2.5-coder:14b                    # you run this yourself; nothing downloads automatically
$env:OLLAMA_CONTEXT_LENGTH = "16384"             # longer context for tool outputs (uses more VRAM)
ollama serve
```

Agent steps include long tool outputs. Ollama silently drops the oldest messages of a request that is too long, so the
agent shortens older tool output first (see `context_length` above). 16384 is enough; 32768 is optional, keeps more
detail and used about 6.7 GB for `qwen3.5:9b` on the test machine.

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
torch.

`nvidia-smi` shows the newest CUDA version your driver supports. To add a CUDA build to this venv, pick the
command for your CUDA version at https://pytorch.org/get-started/locally/. For example:

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python main.py --test-tool inspect_pytorch_environment
```

These two commands have not been tested in this project.
