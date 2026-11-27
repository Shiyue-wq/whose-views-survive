"""Step 5 - automated LLM summarization pipeline (deliverable 4).

The prompt is frozen (common.PROMPT, verbatim from the proposal) and decoding is greedy
(temperature 0), so the only thing that varies across calls is the input set.

Backends
  openai : GPT-4o mini through the OpenAI Python API (proposal default; needs OPENAI_API_KEY)
  mlx    : local open-weight instruct models on Apple silicon (4-bit, mlx-lm), used here
           because no OpenAI key was available in this environment.

Usage
  python -I src/05_summarize.py --design main --summarizer qwen2.5-7b
  OPENAI_API_KEY=... python -I src/05_summarize.py --design main --summarizer gpt-4o-mini
  ANTHROPIC_API_KEY=... python -I src/05_summarize.py --design main --summarizer claude-haiku-5.5

Output: outputs/summaries/<design>__<summarizer>.jsonl  (resumable: finished set_ids are skipped)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, SUMM, SUMMARIZERS, word_count  # noqa: E402

MAX_TOKENS = 320


def load_prompts(design):
    with open(PROCESSED / f"prompts_{design}.jsonl") as f:
        return [json.loads(l) for l in f]


def done_ids(path):
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(l)["set_id"] for l in f if l.strip()}


def run_openai(model, todo, out_path, workers=8):
    """Parallel calls (independent requests, so results do not depend on the order); each finished
    summary is appended immediately, so an interrupted run resumes where it stopped."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    lock = threading.Lock()

    def one(p):
        for attempt in range(10):
            try:
                t0 = time.time()
                r = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=MAX_TOKENS, seed=1007,
                    messages=[{"role": "user", "content": p["prompt"]}])
                text = r.choices[0].message.content.strip()
                return dict(set_id=p["set_id"], summarizer=model, summary=text, summary_words=word_count(text),
                            seconds=round(time.time() - t0, 2), prompt_tokens=r.usage.prompt_tokens,
                            completion_tokens=r.usage.completion_tokens,
                            system_fingerprint=getattr(r, "system_fingerprint", None))
            except Exception as e:  # rate limits / transient errors (the message is not printed: it may echo headers)
                wait = min(60, 2 ** attempt)
                print("retry", attempt, type(e).__name__, "sleep", wait, flush=True)
                time.sleep(wait)
        raise RuntimeError(f"OpenAI call failed 10 times for {p['set_id']} (rate limit or quota?)")

    done_n, tokens = 0, [0, 0]
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, p) for p in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done_n += 1
                tokens[0] += rec["prompt_tokens"]
                tokens[1] += rec["completion_tokens"]
                if done_n % 50 == 0 or done_n == len(todo):
                    print(f"  {done_n}/{len(todo)}  tokens in/out {tokens[0]:,}/{tokens[1]:,}", flush=True)


def run_mlx(model_id, todo, out_path, batch_size):
    from mlx_lm import batch_generate, load

    model, tok = load(model_id)
    with open(out_path, "a") as f:
        for b in range(0, len(todo), batch_size):
            chunk = todo[b: b + batch_size]
            ids = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]}],
                                           add_generation_prompt=True, tokenize=True) for p in chunk]
            ids = [x["input_ids"] if isinstance(x, dict) else list(x) for x in ids]
            t0 = time.time()
            res = batch_generate(model, tok, ids, max_tokens=MAX_TOKENS)   # default sampler = greedy
            dt = (time.time() - t0) / len(chunk)
            for p, text, pid in zip(chunk, res.texts, ids):
                text = text.strip()
                rec = dict(set_id=p["set_id"], summarizer=model_id, summary=text, summary_words=word_count(text),
                           seconds=round(dt, 2), prompt_tokens=len(pid))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(b + batch_size, len(todo))}/{len(todo)}  {dt:.1f}s/summary", flush=True)


def main(design, summarizer, batch_size, limit, workers=8):
    cfg = SUMMARIZERS[summarizer]
    prompts = load_prompts(design)
    out_path = SUMM / f"{design}__{summarizer}.jsonl"
    done = done_ids(out_path)
    todo = [p for p in prompts if p["set_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"{design} / {summarizer}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    if cfg["backend"] == "openai":
        run_openai(cfg["model"], todo, out_path, workers)
    elif cfg["backend"] == "anthropic":
        from summarize_anthropic import run_anthropic   # Claude backend lives in its own module

        run_anthropic(cfg["model"], todo, out_path, workers, word_count)
    else:
        run_mlx(cfg["model"], todo, out_path, batch_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--summarizer", default="qwen2.5-7b", choices=list(SUMMARIZERS))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel API requests (openai backend)")
    a = ap.parse_args()
    main(a.design, a.summarizer, a.batch_size, a.limit, a.workers)
