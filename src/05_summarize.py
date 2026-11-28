"""Step 5: ask each summarizer to summarize every input set.

The prompt is fixed (common.PROMPT, word for word from the proposal). Two backends:
  anthropic : Claude Haiku 5.5 through the Anthropic API (needs ANTHROPIC_API_KEY); see summarize_anthropic.py
  mlx       : local open-weight models (Qwen, Llama) on Apple silicon, with greedy decoding
Each summary is appended to outputs/summaries/<design>__<summarizer>.jsonl as soon as it is written, and input
sets already in that file are skipped, so an interrupted run continues where it stopped.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, SUMM, SUMMARIZERS, word_count  # noqa: E402

MAX_TOKENS = 320    # length limit for the local models (the prompt asks for about 100 words)


def load_prompts(design: str) -> list:
    """Load the prompts of a design.

    Args:
        design (str): Design name, e.g. "main".

    Returns:
        list of dict: One record per input set, with its `set_id` and `prompt`.
    """
    with open(PROCESSED / f"prompts_{design}.jsonl") as prompt_file:
        return [json.loads(line) for line in prompt_file]


def finished_set_ids(path) -> set:
    """Find the input sets that already have a summary in an output file.

    Args:
        path (Path): The summaries file (it may not exist yet).

    Returns:
        set of str: The set_ids that are already summarized.
    """
    if not path.exists():
        return set()
    with open(path) as summary_file:
        return {json.loads(line)["set_id"] for line in summary_file if line.strip()}


def run_mlx(model_id: str, todo: list, out_path, batch_size: int) -> None:
    """Summarize input sets with a local model through MLX, one batch at a time, appending each summary.

    Args:
        model_id (str): The model on Hugging Face, e.g. "mlx-community/Qwen2.5-7B-Instruct-4bit".
        todo (list of dict): The prompt records still to summarize.
        out_path (Path): The summaries file to append to.
        batch_size (int): How many prompts to generate at once.
    """
    from mlx_lm import batch_generate, load

    model, tokenizer = load(model_id)
    with open(out_path, "a") as out_file:
        for start in range(0, len(todo), batch_size):
            batch = todo[start: start + batch_size]
            token_ids = [tokenizer.apply_chat_template([{"role": "user", "content": record["prompt"]}],
                                                       add_generation_prompt=True, tokenize=True)
                         for record in batch]
            token_ids = [ids["input_ids"] if isinstance(ids, dict) else list(ids) for ids in token_ids]
            start_time = time.time()
            result = batch_generate(model, tokenizer, token_ids, max_tokens=MAX_TOKENS)   # default sampler = greedy
            seconds_each = (time.time() - start_time) / len(batch)
            for record, text, ids in zip(batch, result.texts, token_ids):
                text = text.strip()
                summary = dict(set_id=record["set_id"], summarizer=model_id, summary=text,
                               summary_words=word_count(text), seconds=round(seconds_each, 2), prompt_tokens=len(ids))
                out_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
            out_file.flush()
            print(f"  {min(start + batch_size, len(todo))}/{len(todo)}  {seconds_each:.1f}s/summary", flush=True)


def main(design: str, summarizer: str, batch_size: int, limit: int, workers: int = 8) -> None:
    """Summarize every input set of a design that has no summary yet.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, one of the keys of common.SUMMARIZERS.
        batch_size (int): Prompts per batch for the local models.
        limit (int): Summarize at most this many input sets (0 = all), for quick tests.
        workers (int): Parallel API requests for the Claude backend.
    """
    config = SUMMARIZERS[summarizer]
    prompts = load_prompts(design)
    out_path = SUMM / f"{design}__{summarizer}.jsonl"
    finished = finished_set_ids(out_path)
    todo = [record for record in prompts if record["set_id"] not in finished]
    if limit:
        todo = todo[:limit]
    print(f"{design} / {summarizer}: {len(finished)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    if config["backend"] == "anthropic":
        from summarize_anthropic import run_anthropic   # the Claude backend lives in its own module

        run_anthropic(config["model"], todo, out_path, workers)
    else:
        run_mlx(config["model"], todo, out_path, batch_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", required=True)
    parser.add_argument("--summarizer", default="qwen2.5-7b", choices=list(SUMMARIZERS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8, help="parallel API requests (Claude backend)")
    args = parser.parse_args()
    main(args.design, args.summarizer, args.batch_size, args.limit, args.workers)
