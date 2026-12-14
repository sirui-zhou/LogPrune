# LogPrune: Low-Cost Hybrid Parser Collaboration with Deterministic Verification for Log Parsing


LogPrune couples three components:

1. **A lightweight parser** that groups logs with a Drain-style prefix tree, splits
   impure groups and rebuilds an initial template per group.
2. **A batched LLM parser** that revises only the templates needing semantic
   correction, at most 400 templates per request.
3. **A deterministic verifier** that accepts a revision only if every literal it keeps
   appears in the logs of its group and the template replays those logs; otherwise the
   initial template is kept.

# 1. Quick Start

### Step 1: Clone the repo

```bash
git clone https://github.com/<your-org>/LogPrune.git
cd LogPrune
```

### Step 2: Environment

```bash
conda create -n logprune python=3.10
conda activate logprune
pip install -r requirements.txt
```

### Step 3: Add the API key

```bash
export DEEPSEEK_API_KEY=sk-...          # Linux / macOS
set DEEPSEEK_API_KEY=sk-...             # Windows
```

Optional: `DEEPSEEK_MODEL` (default `deepseek-flash`), `DEEPSEEK_API_BASE`.

### Step 4: Run the Apache example

```bash
bash run.sh Apache
python evaluation/score.py --pred_dir _pred --datasets Apache
```

Expected: `GA 99.7-99.8 / PA 97.0 / FGA 94.7-94.8 / FTA 80.7-80.9` (single run vs. the four-run mean in the paper).

# 2. Run more datasets

The repository ships the Drain input for all 14 LogHub-2.0 datasets
(`pdr/results/drain2/`), so no raw-log preprocessing is needed. Only the ground truth
must be downloaded.

### Step 1: Download LogHub-2.0

Download the 14 datasets from <https://zenodo.org/records/8275861> and convert each to
the structured CSV used by LogPAI:

```
dataset/<Dataset>/<Dataset>_sub20000.log_structured.csv
```

`dataset/Apache/` is provided as an example.

### Step 2: Run all datasets

```bash
bash run.sh all
python evaluation/score.py --pred_dir _pred
```

Expected averages over four runs: `GA 95.7 / PA 87.8 / FGA 92.9 / FTA 79.8`, with 17
LLM calls and about 161k tokens in total.

# 3. Repository layout

```
LogPrune/
├── run.py                   end-to-end runner
├── run.sh                   example driver (single dataset or all)
├── logprune/
│   ├── cache/               store.py  tree.py  policy.py
│   ├── parser/              light.py  group.py  revise.py  llm.py
│   │                        cluster.py  triage.py  gate.py  learner.py  semantic.py
│   └── verifier/            check.py  rules.py  standardize.py  operators.py
│                            normalize.py  parens.py  replay.py  audit.py  normops.py
├── evaluation/score.py      GA / PA / FGA / FTA over a prediction directory
├── metrics.py               GA / PA / FGA / FTA implementation (LogPAI metrics)
├── templates.py             template rebuild from Drain groups
├── pdr/vendor/              vendored LogPAI evaluation code
├── pdr/results/drain2/      precomputed Drain output for the 14 datasets
├── dataset/Apache/          example dataset (logs + ground truth)
├── demo.py                  offline self-check, no key and no ground truth
└── requirements.txt
```

# 4. Optional: local model

The reported results do **not** use a local model (`NO_LOCAL_MODEL=1`). If you want the
optional T5 refinement stage, install `torch` and `transformers`, put a
sequence-to-sequence checkpoint under `models_t5/flan-distill/`, and unset
`NO_LOCAL_MODEL`.

# 5. Citation

```bibtex
@inproceedings{zhou2026logprune,
  title     = {LogPrune: Low-Cost Hybrid Parser Collaboration with Deterministic
               Verification for Log Parsing},
  author    = {Zhou, Sirui and Zhou, Hongwei and Wang, Chao and Yang, Xiaomei and
               Zhang, Yuchen and Wang, Yongwei},
  booktitle = {ICDF2C},
  year      = {2026}
}
```
