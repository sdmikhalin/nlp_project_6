# How small can a model be and still use tools?

Four dense Qwen3 checkpoints, two decoding modes and 48 held-out BFCL V4 tasks produce 384 scored responses. At 1.7B, 4B and 8B, constrained accuracy is 40/48, 42/48 and 43/48. The technical report is [report.pdf](report.pdf).

## Inspect the saved results on CPU

From the repository root, run the commands below. The notebook runs in analysis mode by default and includes the executed tables, figure and examples. It reads the three CSV exports from the completed experiment. The matched-case file contains only responses whose correctness changed between adjacent sizes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m ipykernel install --sys-prefix --name python3
jupyter nbconvert --to notebook --execute --inplace experiment.ipynb
```

## Generate fresh predictions on GPU

The observed Colab run used Python 3.13.18, Tesla T4, PyTorch 2.14.1+cu130 and the inference-library versions in requirements.txt. Use a CUDA-enabled PyTorch build compatible with the host driver. In a Colab GPU runtime, clone or upload this repository, change into its root, and run the following in a terminal (in a notebook, use %pip and prefix shell commands with !).

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
python evaluation.py
python run_experiment.py
```

The runner fetches hash-checked BFCL files from GitHub and pinned public model revisions from Hugging Face. It caches the models locally. Set QWEN_RUN_DIR before running to choose a persistent output directory, for example a mounted Drive path. The default is runs/. Resume by repeating the command with the same configuration. After six tasks per category it writes stage1. After twelve it writes full48, including answers.jsonl, errors.csv, by_category.csv and size_comparison.csv. Repository results/ preserves the supplied final aggregate and discordant-pair exports. To run inference through the notebook and analyse the fresh results, set RUN_INFERENCE=True in the first code cell.

## Split, prompts and scoring

evaluation.py regenerates split_ids.json in memory and checks equality when run directly. It excludes 20 pilot IDs, selects 12 distinct IDs in each of four categories using the frozen ordering and seeds, and tests the evaluator with acceptable calls. There is no training split or fine-tuning. The call to generate receives tool documentation and user messages; references enter grade only after generation. The downloaded upstream AST scoring functions use the Python branch with original dotted tool names. Each mode receives the same prompt, non-thinking chat template, NF4 weights, greedy selection and 512-token cap.

Strict accuracy requires parseable JSON, a valid envelope and all calls passing BFCL. The fence diagnostic removes one outer Markdown fence and rechecks the contents. A change after constrained decoding can also involve different tools, argument values or call counts.

## Files

run_experiment.py contains the model revisions, prompt, inference and checkpointing. 
evaluation.py defines the split and task-level checks. 
exports.py computes both stages' summaries from individual records. 
experiment.ipynb analyses the completed run. The report uses only full48.


