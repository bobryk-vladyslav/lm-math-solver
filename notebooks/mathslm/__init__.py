"""mathslm: helpers for grade-5 Ukrainian math with Gemma-3-4B / MamayLM-4B.

    data      loading, validation split, templates, jsonl files
    eval      canonical answers, CoT answer extraction, accuracy, submissions
    tool      program extraction and the sandboxed executor
    prompts   CoT / Program-of-Thought prompts, hand-written examples, retrieval memory
    model     model loading, batched generation, one model copy per GPU (GPUPool)
    solvers   CoT baseline, Program-of-Thought agent (reflection, voting), STaR
    train     training data filter and parallel LoRA training
    synth     own generator of synthetic problems: template DSL and API
    templates the templates of the generator, per skill
"""
__version__ = "3"

from .data import (
    SEED, seed_everything, find_data_dir, load_data, make_split, mask_numbers, read_jsonl, write_jsonl,
    find_file,
)
from .eval import (
    CANON_RE, NUM_RE, is_canonical, canon_value, canon_str, raw_cot_answer, extract_cot_answer, evaluate,
    per_skill, errors, make_submission, results_frame, PRED_NUM, load_preds, save_result,
)
from .tool import (
    CODE_RE, extract_code, run_code, is_hardcoded,
)
from .prompts import (
    COT_PROMPT, cot_messages, SYSTEM_POT, STATIC_SHOTS, format_problem, code_block, pot_messages, Memory,
)
from .model import (
    MODELS, load_model, cleanup, text_tokenizer, render_chat, GEN_STATS, generate, chat_generate,
    sanity_check, GPUPool, Timer, env_info,
)
from .solvers import (
    solve_cot, vote, REFLECT_MSG, solve_pot, HINT_MSG, star,
)
from .train import (
    SYSTEM_SFT, sft_messages, program_ok, train_parallel,
)
