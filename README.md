# Dataset: LLM-Based Assessment of Information Availability on Public Transparency Portals

Dataset accompanying the paper _"Large Language Models for Automated Content Assessment: An Experimental Study on Public Transparency Auditing"_ .

## Overview

The file `pntp_availability_llm_dataset.csv` contains **1,385 test cases** for the **Availability** assessment item of the Brazilian National Public Transparency Program (_Programa Nacional de Transparência Pública_, PNTP). The cases cover **105 questions** and **19 public entities** from the state of Paraíba, Brazil: 8 municipal executives (city halls), the State Government, 9 municipal councils, and the State Court of Accounts.

Each case corresponds to an _(entity, PNTP question)_ pair, associated with the URL(s) where the required information was located in the official PNTP assessment, as published by the Transparency Radar platform (https://radardatransparencia.atricon.org.br/).

For each case, the dataset provides:

- a **reference label** indicating whether the entity meets the criterion (`True`) or not (`False`), established through manual peer review by two reviewers, based on the requirements of the PNTP 2026 guidelines (_Cartilha do PNTP 2026_);
- the **labels** (`True` / `False`) produced by three LLMs: GPT-5.6-Terra (commercial API), and Qwen3.6:35b and DeepSeek-R1:32b (run locally via Ollama).

Class distribution in the reference labels: 656 `True` (47.4%) and 729 `False` (52.6%).

> In the original PNTP terminology, `True` corresponds to _"Atende"_ (meets the criterion) and `False` to _"Não Atende"_ (does not meet the criterion).

## Data dictionary

| Column                           | Description                                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `case_id`                        | Sequential test case identifier.                                                                              |
| `entity_id`                      | Identifier of the public entity.                                                                              |
| `entity_name`                    | Name of the public entity (in Portuguese).                                                                    |
| `entity_type`                    | `Municipal Executive`, `Municipal Council`, `State Government`, or `Court of Accounts`.                       |
| `branch`                         | `Executive`, `Legislative`, or `Court of Accounts`.                                                           |
| `dimension`                      | PNTP thematic dimension number.                                                                               |
| `dimension_name`                 | Thematic dimension name (English translation).                                                                |
| `question_code`                  | PNTP question code (e.g., `6.4`). Read as text, since `11.1` ≠ `11.10`.                                       |
| `question_pt`                    | PNTP question statement, in the original Portuguese.                                                          |
| `assessment_item`                | PNTP assessment item (always `Availability`).                                                                 |
| `reference_url`                  | URL(s) reported in the official assessment; multiple URLs are separated by `;`.                               |
| `reference_compliant`            | Reference label: `True` if the entity meets the criterion, `False` otherwise.                                 |
| `gpt_5_6_terra_compliant`        | Label assigned by GPT-5.6-Terra (`True` / `False`).                                                           |
| `qwen3_6_35b_compliant`          | Label assigned by Qwen3.6:35b (`True` / `False`).                                                             |
| `qwen3_6_35b_format_failure`     | `True` when the model output could not be parsed by the pipeline and the case was labeled `False` by default. |
| `qwen3_6_35b_time_s`             | Processing time for the case, in seconds.                                                                     |
| `deepseek_r1_32b_compliant`      | Label assigned by DeepSeek-R1:32b (`True` / `False`).                                                         |
| `deepseek_r1_32b_format_failure` | Same as above, for DeepSeek-R1:32b.                                                                           |
| `deepseek_r1_32b_time_s`         | Processing time for the case, in seconds.                                                                     |

Per-case processing time for GPT-5.6-Terra is not provided, since it was estimated in aggregate per entity (see Section 4.5 of the paper).

## Reproducing the metrics

```python
import pandas as pd
from sklearn.metrics import f1_score

d = pd.read_csv('pntp_availability_llm_dataset.csv', dtype={'question_code': str})
y = d['reference_compliant']
for m in ['gpt_5_6_terra', 'qwen3_6_35b', 'deepseek_r1_32b']:
    print(m, round(f1_score(y, d[f'{m}_compliant']) * 100, 1))
# gpt_5_6_terra 93.2 | qwen3_6_35b 77.2 | deepseek_r1_32b 71.6
```

## Notes

- Transparency portals are dynamic: the current content of the URLs may differ from the content assessed in the experiment.
- The content extracted from the portals, as well as the justifications and evidence produced by the models, are not released, since they may contain personal data (e.g., names and salaries of public servants).
- The pipeline source code and the full prompt texts are not released due to institutional restrictions; their structure is described in Section 3.3 of the paper.