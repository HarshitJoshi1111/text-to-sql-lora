# Text-to-SQL with LoRA on a laptop

Fine-tunes small Qwen2.5 Instruct models to turn a question about a table into an SQLite query, on WikiSQL, with QLoRA on an 8 GB Apple M1 (mlx-lm). The 1.5B model goes from 46.6 % to 87.4 % execution accuracy after training on 2,000 questions for under three hours. Every model is scored on the same 500 test questions, and the queries are run against the real tables, so a query counts as correct when it returns the right result, however it is written.

Work in progress: the next steps are listed at the end.

## Data and evaluation

[WikiSQL](https://github.com/salesforce/WikiSQL) (BSD-3-Clause) has 80,000 questions on 24,000 Wikipedia tables, each with the true SQL query. Questions whose true query returns nothing are left out ([reports/data.md](reports/data.md)):

| split | questions used | used for |
|---|---|---|
| train | 51,987 | fine-tuning (the runs use 1,000 to 4,000 of them) |
| dev | 7,762 | validation loss (500 sampled) |
| test | 14,580 | evaluation (500 sampled, the same for every model) |

The test tables never appear in training. The prompt holds the table schema, 3 example rows (so the model sees how values are spelled and whether numbers are stored as text) and the question; the answer is one query.

Metrics:

- **execution accuracy**: the generated query returns the same result as the true query (main metric)
- **exact match** of the normalised query text
- **runs**: the query executes without an error

With 500 questions, an accuracy near 80 % has a 95 % interval of about ±3.5 points, so smaller differences between runs are not reliable.

## Results

| model | execution accuracy | exact match | runs | seconds per question |
|---|---|---|---|---|
| Qwen2.5-0.5B, zero-shot | 23.2 % | 14.2 % | 46.2 % | 0.53 |
| Qwen2.5-1.5B, zero-shot | 46.6 % | 34.6 % | 63.0 % | 1.60 |
| Qwen2.5-0.5B + LoRA, 4,000 questions | 78.2 % | 70.4 % | 99.0 % | 0.37 |
| Qwen2.5-0.5B + LoRA, 2,000 questions, rank 4 | 80.8 % | 72.8 % | 99.0 % | 0.33 |
| **Qwen2.5-1.5B + LoRA, 2,000 questions** | **87.4 %** | **78.2 %** | **99.8 %** | 0.97 |

All models are 4-bit quantised. Without fine-tuning, about half of the 0.5B model's queries do not run at all (unknown columns, broken syntax). After fine-tuning almost every query runs, and the remaining errors are about meaning: a condition on the wrong column or a wrong aggregation. Full tables, including the error types per run: [reports/results.md](reports/results.md).

![Execution accuracy against training questions](reports/figures/accuracy_vs_questions.png)

## Ablations

| run | training questions | LoRA rank | trainable parameters | training time | peak memory | execution accuracy |
|---|---|---|---|---|---|---|
| 0.5B | 1,000 | 8 | 4.4 M | 22 min | 2.2 GB | 73.2 % |
| 0.5B | 2,000 | 8 | 4.4 M | 41 min | 2.2 GB | 76.8 % |
| 0.5B | 4,000 | 8 | 4.4 M | 62 min | 2.2 GB | 78.2 % |
| 0.5B | 2,000 | 4 | 2.2 M | 41 min | 2.1 GB | 80.8 % |
| 0.5B | 2,000 | 16 | 8.8 M | 30 min | 2.2 GB | 72.8 % |
| 1.5B | 2,000 | 8 | 9.2 M | 172 min | 4.1 GB | 87.4 % |

- **More data** helps, but less each time: 73.2 % with 1,000 questions, 78.2 % with 4,000.
- **Rank**: a higher rank did not help. Rank 4 scored best (80.8 %) and rank 16 worst (72.8 %); with one run per setting, only the gap between those two is clearly larger than the noise.
- **Model size** matters most: with the same 2,000 questions, the 1.5B model is about 10 points better than the 0.5B model.

## Why the wrong answers are wrong

`python -m src.analyze` compares every wrong query with the true one part by part ([reports/errors.md](reports/errors.md)). Two findings:

**Most wrong conditions come from not seeing the table.** The prompt shows only 3 rows. To put a name on the right column, the model has to guess whether it is, for example, an opponent or a partner. For the 1.5B model, in 13 of 14 answers with a condition on a wrong column, the value appears in the table only under the true column, so looking up the question's words in the table cells would catch most of these.

**Part of the aggregation errors are errors in WikiSQL.** Checked by hand for the fine-tuned 0.5B model (4,000 questions), 17 of 33 answers with a different aggregation fit the question better than the true query (for example `SUM` instead of `COUNT` for "What is the total attendance for Candlestick Park?"). In 8 of them that is the only difference, so 1.6 % of the questions count a right answer as wrong. The evaluation set is left unchanged so the numbers stay comparable with other WikiSQL results.

## Training details

QLoRA with [mlx-lm](https://github.com/ml-explore/mlx-lm): the 4-bit base model stays frozen and only small low-rank matrices in every transformer layer are trained (about 1 % of the parameters). Settings in [params.yaml](params.yaml):

- batch size 2 with 2 steps of gradient accumulation (batches of 4 ran out of memory on 8 GB), gradient checkpointing
- learning rate 5e-5 with warm-up and cosine decay, one pass over the training questions
- loss only on the SQL answer, not on the schema and question
- examples longer than 768 tokens left out (fewer than 0.1 %), after a run turned NaN on them
- the 1.5B run in float32, because its loss turned NaN in float16 and bfloat16

## Run it

Needs a Mac with Apple silicon (mlx).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make data         # download WikiSQL, build the training, validation and evaluation sets
make baseline     # zero-shot scores of both models
make train        # main LoRA run (0.5B, 4,000 questions) and its evaluation
make ablations    # the other runs
make report       # tables and figures in reports/
make analyze      # error analysis
make test lint
```

## Project structure

```
src/
  download.py, wikisql.py, prepare.py   WikiSQL data, tables in SQLite, the fixed question sets
  prompts.py                            schema, example rows and question as chat messages
  generate.py, evaluate.py, sql_text.py generation, execution accuracy, query normalisation
  train.py                              LoRA fine-tuning with mlx-lm
  analyze.py, report.py                 error analysis, result tables and figures
tests/                                  unit tests
reports/                                results, error analysis, loss curves
params.yaml                             all settings
```

## Next steps

- Look up the question's words in the table cells and add the matching column and value to the prompt, to fix the wrong-column conditions found in the error analysis.
- Merge the adapter into the model, quantise it and measure the speed, then a small demo.
