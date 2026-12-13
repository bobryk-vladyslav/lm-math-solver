---
title: Homework 4 -- Small LLMs for Ukrainian grade-5 math
author: Vladyslav Bobryk
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction
The task is to answer 3 561 grade-5 math problems in Ukrainian (29 skills) with Gemma-3-4B-it or MamayLM-Gemma-3-4B-IT.   
The metric is exact match of the canonical answer (`1220`, `17.7`, `9/10`).    
The final system is an agent: MamayLM writes a short Python program, a sandbox runs it, and three verified solutions of similar problems are retrieved from memory into the prompt.    
Validation accuracy went from 0.817 (chain-of-thought) to 0.997, public LB from 0.805 to 0.996.    
LoRA fine-tuning did not beat this agent.

**Pipeline:** 

![Final pipeline](images/pipeline.png)

## Data and validation (`mathslm-eda-preprocessing.ipynb`)

| observation                       | number                                                                                | decision                                                        |
|-----------------------------------|---------------------------------------------------------------------------------------|-----------------------------------------------------------------|
| Common templates                  | 218 texts (problem templates), 7.2 % of val rows have a text unseen in the train part | retrieve solved examples by text (RAG)                          |
| Format is also part of the metric | 1 366 integer, 136 decimal, 24 fraction answers                                       | canonical and agreed form of answers, normalization is required |
| Hidden rule in D-MUL10            | `1,012 : 1000 = 0.001012`, but `926 : 1000 = 463/500`                                 | decimals as `Decimal`, integer division as `Fraction`           |


Validation is an 80/20 split of `train.csv` stratified by skill (split per skill, not per all dataset randomly): 1 220 problems for memory and training data, 306 for all comparisons.

## Baseline: chain-of-thought
**Solution:** a Ukrainian CoT (chain of thought) prompt with the `Відповідь: <число>` output format + greedy decoding + answer normalisation (`1 220` → `1220`, `18/20` → `9/10`).    
**Result:** 0.817 on validation for both models and 0.805 on LB for MamayLM.

**Explanations and conclusions:**    
Normalisation alone adds 11.8 pp for MamayLM. The models understand the problems but cannot calculate - 15 skills at 100 %, including all word problems and equations, but MamayLM solves only 42-64 % of decimal problems and 50 % of remainder division and GCD.    
Only 7-8 of 56 errors are typical misconceptions, the rest are errors like `558 + 495 = 10053`.   

**Runtime:**   
Unsloth runs Gemma-3 in float32 on T4, so the test took 109 min. Later steps run one model copy per GPU.

## Agent (`mathslm-prompting-agent.ipynb`)
Each run adds one component (Appendix, A1-A2):

- Tool: The program runs in a sandbox and a 2 s limit. Without examples accuracy falls to **0.582** (27% programs crash, others divide with `float`), but 4 fixed examples already give 0.869.
- Memory (STaR): The model solved the 1 220 train problems (offline). A program goes into memory only if its executed answer is correct and it does not hard-code the number. Failed problems get samples and then the answer as a hint.     
  The result: 1 206 verified programs (98.9 %).     
  Using RAG, the 3 most similar ones as examples give **0.974**, **LB 0.987**.
- Memory key: The remaining errors were `207 : 10 → 20.7`: the key masked `207` and `1,012` the same way, so integer divisions got decimal examples. Keeping integers and decimals apart gives **0.997** and **LB 0.99625**, the best run.
- Reflection and voting: Reflection is an error message going back to the model for 2 rounds. Voting is 2 additional programs with higher temperature + 3 more if their answers disagree. Those approaches changed nothing at this point: no program fails and 99.3 % of answers are unanimous.

Gemma writes better code without examples (**0.781** vs **0.582**) but ends at **0.987-0.990** because of the F-MIXED problems, where the memory has gaps.

## Fine-tuning (`mathslm-finetune.ipynb`)
The goal was to move the conventions from examples into weights.

**Training data:** 999/1206 own programs (exact types only, no `float`), and 3478 problems from my template generator (`mathslm.synth`) with reference programs.    

**QLoRA with Unsloth:** r = 16, lr=2e-4, 2 epochs, 16 examples per step, loss on the program only, two runs in parallel on two T4 (8 and 28 min).

| run                        | val, no examples | val, + 3 retrieved | LB      |
|----------------------------|------------------|--------------------|---------|
| `ft_real` (999)            | 0.922            | **0.990**          | 0.99531 |
| `ft_real_synth` (4 477)    | **0.974**        | 0.984              | -       |
| `ft_full` (+ val programs) | -                | -                  | 0.99531 |

Without examples the adapters repeat the base model's mistakes (`float` in volume and fraction problems, `Decimal` for integer division, percents). Synthetic data adds 5 pp but breaks rounding.    
With examples, the adapters are slightly below the base model. Own programs add little new knowledge. 

The `ft_real` adapter is published: [garkling/MamayLM-4B-uk-math-pot-lora](https://huggingface.co/garkling/MamayLM-4B-uk-math-pot-lora).

## Final submissions
1. `submission_pot_rag3s.csv` (`mathslm-prompting-agent`): MamayLM + tool + 3 retrieved examples - val 0.997, LB **0.99625**.
2. `submission_ft_real_rag3s.csv` (`mathslm-finetune`): LoRA MamayLM + 3 retrieved examples - val 0.990, LB 0.99531.


## Unsuccessful experiments and conclusions
**Did not help:**
- the tool without examples
- reflection and voting once examples are good
- LoRA on own programs or on synthetic data
- Gemma with the final memory.

**Helped:** 
- arithmetic in Python
- the result type as the format
- retrieved verified examples (+16 pp)
- a memory key that separates integers and decimals
- one model per GPU (test in 26 min instead of 109).

The model mostly needed conventions (exact arithmetic and format), not more mathematics, and examples in the prompt taught them better than LoRA.

## Reproduction
Kaggle, GPU T4 x2, Internet on, seed 42.    
File `notebooks/requirements.txt` lists the versions and the install order.    
Shared code is the package `notebooks/mathslm/`: 
1. `data` (loading, split), 
2. `eval` (canonical answers, metric, submissions), 
3. `tool` (sandbox), 
4. `prompts` (prompts, retrieval memory), 
5. `model` (generation, one model per GPU), 
6. `solvers` (CoT, agent, STaR), 
7. `train` (LoRA), 
8. `synth` and `templates` (synthetic generator).

Upload the `mathslm` folder (as a zip, so the folder is kept) as the Kaggle dataset `mathslm-utils` and add it with the competition data to every notebook.

| # | notebook                    | extra inputs                   | accelerator | time   |
|---|-----------------------------|--------------------------------|-------------|--------|
| 1 | `mathslm-eda-preprocessing` | -                              | T4 x2       | ~2.5 h |
| 2 | `mathslm-prompting-agent`   | output of 1                    | T4 x2       | ~2-3 h |
| 3 | `mathslm-finetune`          | output of 2, secret `HF_TOKEN` | T4 x2       | ~2 h   |

## References
Marta Sumyk and Oleksandr Kosovan. Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026 · Wei et al. Chain-of-Thought, 2022 · Gao et al. PAL, 2022 · Chen et al. Program of Thoughts, 2022 · Yao et al. ReAct, 2022 · Shinn et al. Reflexion, 2023 · Wang et al. Self-Consistency, 2022 · Zelikman et al. STaR, 2022 · Liu et al. What Makes Good In-Context Examples, 2021 · Hu et al. LoRA, 2021 · Dettmers et al. QLoRA, 2023 · Gemma 3 and MamayLM model cards · Unsloth, TRL docs · lecture "Agents" (UCU AI 2026)

## Appendix A. Tables and figures

![Validation accuracy by step](images/val_accuracy.png)

![Problems and answer types per skill](images/eda_skills.png)

**A1. Agent runs on val (306 problems).** Rows in italics were built from the previous row's outputs (only the new step was computed).

| run                                    | MamayLM   | exec failures | Gemma         |
|----------------------------------------|-----------|---------------|---------------|
| CoT                                    | 0.817     | -             | 0.817         |
| program, no examples                   | 0.582     | 26.8 %        | 0.781 (9.2 %) |
| + 4 static examples                    | 0.869     | 4.3 %         | -             |
| + 3 retrieved, key "all numbers -> 0"  | 0.974     | 0             | 0.990         |
| *+ reflection*                         | 0.974     | 0             | 0.990         |
| *+ voting*                             | 0.977     | 0             | -             |
| + 3 retrieved, key "integer / decimal" | **0.997** | 0             | 0.987         |
| *+ voting*                             | 0.997     | 0             | 0.990         |

**A2. Per skill (val), skills where the methods differ.** 

CoT: MamayLM chain-of-thought.    
LoRA columns: `ft_real` with 3 retrieved examples, `ft_real_synth` without examples.   
4 static - 4 static examples without retrieval.    
New key - key "integer / decimal".    

| skill       | n  | CoT  | 4 static | 3 retrieved | 3 retrieved, new key | LoRA real, + 3 retrieved | LoRA real+synth, no examples |
|-------------|----|------|----------|-------------|----------------------|--------------------------|------------------------------|
| D-SUB       | 12 | 0.42 | 1.00     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| D-MUL10     | 12 | 0.58 | 0.75     | 0.67        | 1.00                 | 1.00                     | 0.92                         |
| N-DIVREM    | 12 | 0.50 | 1.00     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| N-ADD-MULTI | 12 | 0.50 | 1.00     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| N-GCD       | 10 | 0.50 | 1.00     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| F-REDUCE    | 11 | 0.64 | 0.36     | 0.73        | 1.00                 | 1.00                     | 1.00                         |
| F-MIXED     | 7  | 1.00 | 0.29     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| N-LCM       | 9  | 0.67 | 0.22     | 1.00        | 1.00                 | 1.00                     | 1.00                         |
| N-ROUND     | 12 | 0.75 | 1.00     | 1.00        | 1.00                 | 1.00                     | 0.42                         |
| P-PCT       | 12 | 0.75 | 0.92     | 1.00        | 1.00                 | 0.83                     | 1.00                         |
| AVG         | 12 | 1.00 | 0.67     | 0.92        | 0.92                 | 1.00                     | 1.00                         |
| G-AREA      | 3  | 1.00 | 1.00     | 1.00        | 1.00                 | 0.67                     | 1.00                         |

**A3. STaR memory.** 

1206/1220 problems have a verified program: 
- 1 026 greedy (`temperature=0`)
- \+ 149 from samples (`temperature=0.7`)
- \+ 31 after the answer hint.

Unsolved skills: F-MIXED 10, F-REDUCE 4.

**A4. Fine-tuning runs.**

| run             | examples | steps | time     | s/step | peak GPU memory | train loss    |
|-----------------|----------|-------|----------|--------|-----------------|---------------|
| `ft_real`       | 999      | 125   | 7.9 min  | 3.78   | 8.0 GB          | 0.50 -> 0.054 |
| `ft_real_synth` | 4 477    | 560   | 27.5 min | 2.95   | 9.2 GB          | 0.87 -> 0.019 |
| `ft_full`       | 4 735    | 592   | 30.9 min | 3.13   | 8.5 GB          | 0.80 -> 0.031 |

![LoRA training loss](images/sft_loss.png)
