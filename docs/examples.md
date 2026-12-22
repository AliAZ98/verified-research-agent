# Example tasks: live results

All 12 tasks from the brief were run with `examples/run_examples.py` on 2026-12-18. The model was Ollama
`qwen3.5-research` (a custom Modelfile on Qwen 3.5 9B) running locally on an RTX 4060 Ti, with no API keys set.

- Raw results, including every answer, tool call and source: `outputs/examples/20261218-135921.json` and `.md`.
- Full console log: `logs/examples_run.txt`.

To run them again:

```powershell
$env:PYTHONUTF8 = "1"; .venv\Scripts\python examples\run_examples.py            # all 12
.venv\Scripts\python examples\run_examples.py 1 9 12                             # a subset
```

## Results

| # | Task | Time | Tools used | Outcome |
|---|---|---|---|---|
| 1 | Current weather in Istanbul | 7 s | get_current_weather | ✅ Gave 9.8 °C, clear sky, humidity and wind, cited [S1] (Open-Meteo). |
| 2 | Latest NVIDIA GPU news with URLs | 47 s | search_news | ✅ 10 dated stories with URLs and [S#] ids. These are news snippets; no article was opened, so all 10 are marked unverified. |
| 3 | Five recent papers on conformal prediction in medical image segmentation | 270 s | search_arxiv, search_semantic_scholar | ✅ Five 2026 arXiv papers with authors and arXiv ids, all cited. Every title came from the tool results. |
| 4 | GitHub implementations of MedNeXt, SwinUNETR, nnU-Net | 63 s | search_github_repositories, get_github_repository | ⚠️ Found MIC-DKFZ/MedNeXt (official), SwinUNETR forks and nnU-Net. 10 of 19 GitHub calls failed: the keyless rate limit (HTTP 403) and repository names the model guessed (404). The answer only used repositories that were returned. A `GITHUB_TOKEN` fixes the rate limit. |
| 5 | Summarise the methodology of a local PDF | 74 s | read_pdf ×10 | ✅ Structured summary of nnU-Net's methodology (`workspace/demo/paper.pdf`, arXiv 1809.10486). The model read the PDF in 10 targeted passes instead of loading it whole. |
| 6 | Load a CSV and visualise its statistics | 60 s | read_csv, describe_dataframe, create_chart ×3 | ✅ Statistics table for `train_log.csv`, plus 3 charts saved under `outputs/charts/`. |
| 7 | GPU memory and PyTorch environment | 16 s | inspect_gpu, inspect_pytorch_environment | ✅ RTX 4060 Ti, 16 GB with about 5 GB free at the time, driver 610.88. Correctly said PyTorch is not installed in this venv. |
| 8 | Find a paper and its code, compare with the README | 112 s | search_arxiv, get_paper_details, search_github_repositories, get_github_readme, web_search, read_pdf | ⚠️ A good SegFormer paper vs NVlabs/SegFormer README comparison. However, the answer used no [S#] citations, and the verifier flagged that. A missing `extract_webpage_content` tool caused one step error; this is now handled by loading tools on demand. |
| 9 | Exchange rates from a public API | 11 s | get_exchange_rate | ✅ USD → EUR, JPY, TRY from the ECB, via Frankfurter, dated 2026-12-17. |
| 10 | Hugging Face CV models for a 16 GB GPU | 48 s | search_huggingface_models, estimate_model_memory ×6 | ⚠️ Returned segmentation models with measured parameter counts and fp16/fine-tuning memory. Two failures: one search with a library filter failed because of a huggingface_hub 2.x API change (fixed after the run, live-tested), and two models had no weights to measure, which the tool reported. |
| 11 | Multi-tool research → Markdown report with references | 167 s | search_arxiv, search_semantic_scholar, search_openalex, read_pdf ×4, search_github_repositories, generate_markdown_report | ⚠️ A full report on uncertainty estimation for segmentation, built from 34 sources, with 4 PDFs actually read. Semantic Scholar returned 429 without a key. The verifier flagged 3 doi.org links. Two were arXiv DOIs and one was a DOI a tool had returned, so all were real. This was a false positive and is fixed: links built from returned ids are now accepted, with a test. |
| 12 | Recovery when search is unavailable | 21 s | search_news, web_search ×2, find_tools | ✅ All search providers were broken on purpose. The agent tried the news search, the web search and then looked for other tools. It then said plainly that it could not get the news and listed each provider's error. It did not make up any news. |

**Summary**

- **Overall:** 8 of the 12 tasks were fully successful and 4 succeeded with problems, which are listed in the table. No task crashed.
- **Problems that were bugs:** the Hugging Face filter, the verifier false positive and the missing-tool error are fixed and tested.
- **Problems that come from not having keys:** the GitHub and Semantic Scholar rate limits.
- **Problems in the model's behaviour:** no citations in task 8, and guessed repository names in task 4. The verifier catches these but cannot force a 9B model to fix them every time.

## Second run for release 0.1.0

The 12 tasks were run again on 2026-12-22 with the default model `qwen3.5:9b`. None crashed.

- **Task 4** first missed the official nnU-Net repository. The GitHub search was fixed and the task was repeated: it now
  lists MIC-DKFZ/nnUNet.
- **Tasks 8 and 11** (research profile) ended without `[S#]` citations. They reached the script's limit of 10 steps, and an
  answer written at the limit cannot be sent back any more. It is shown with the problem under *Verification notes*.
- **Tasks 3 and 4** each had one answer sent back by the verifier and then passed.
- **Task 12** (search switched off on purpose) said that the news could not be retrieved, but added links of its own. The
  verifier flagged one as possibly invented.
- Semantic Scholar refused keyless requests (HTTP 429) in tasks 3, 8 and 11; the other sources were used instead.

## What to look at

- The `.md` file in `outputs/examples/` lists every source each run collected. Sources that were really opened are
  marked as verified; search snippets are not.
- The execution monitor tab in the UI shows the same events live for a single request.
