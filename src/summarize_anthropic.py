"""Claude (Anthropic API) summarizer backend, used by 05_summarize.py.

Kept in its own module so the OpenAI backend contains no Anthropic SDK code.

Settings (frozen for the whole run)
  * model claude-haiku-5-5 (Claude Haiku 5.5), the small, fast Claude model - closest to GPT-4o mini;
  * thinking disabled, so the model answers directly like a non-reasoning summarizer
    (allowed on Haiku 5.5 at the default effort);
  * no sampling parameters: Claude 5.x models reject non-default temperature, so outputs are not
    greedy-deterministic. Each summary is generated once and saved; every later step reads the file;
  * max_tokens 1024 (the prompt asks for ~100 words, so this never truncates a normal answer).

Credentials: only the project's own ANTHROPIC_API_KEY is used, sent to the public API (the base URL is
pinned, so an ANTHROPIC_BASE_URL exported for other tools never redirects these requests).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

API_BASE = "https://api.anthropic.com"
MAX_TOKENS = 1024


def clean_key(raw: str) -> str:
    """Strip whitespace and straight or typographic quotes that sneak in when a key is pasted or typed
    in an editor with smart quotes (e.g. TextEdit), which would otherwise break the HTTP header."""
    return raw.strip().strip("\"'“”‘’").strip()


def make_client() -> anthropic.Anthropic:
    key = clean_key(os.environ.get("ANTHROPIC_API_KEY", ""))
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set - add it to ~/.zshrc (see README), then rerun.")
    # SDK retries 408/409/429/5xx with exponential backoff and honours retry-after.
    return anthropic.Anthropic(api_key=key, base_url=API_BASE, max_retries=8, timeout=120.0)


def request_kwargs(model: str, prompt: str, thinking: str = "disabled") -> dict:
    kw = dict(model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt}])
    if thinking == "disabled":
        kw["thinking"] = {"type": "disabled"}
    return kw


def parse_response(r) -> tuple[str, dict]:
    """Join the text blocks; report why generation stopped (refusal / max_tokens are flagged)."""
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
    info = dict(stop_reason=r.stop_reason, served_model=getattr(r, "model", None),
                prompt_tokens=r.usage.input_tokens, completion_tokens=r.usage.output_tokens)
    if r.stop_reason == "refusal":
        details = getattr(r, "stop_details", None)
        info["refusal_category"] = getattr(details, "category", None) if details else None
    return text, info


def run_anthropic(model: str, todo: list[dict], out_path, workers: int, word_count) -> None:
    client = make_client()
    lock = threading.Lock()

    def one(p):
        t0 = time.time()
        r = client.messages.create(**request_kwargs(model, p["prompt"]))
        text, info = parse_response(r)
        return dict(set_id=p["set_id"], summarizer=model, summary=text, summary_words=word_count(text),
                    seconds=round(time.time() - t0, 2), thinking="disabled", **info)

    done_n, tok, skipped = 0, [0, 0], []
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, p): p["set_id"] for p in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except anthropic.AuthenticationError:
                raise SystemExit("ANTHROPIC_API_KEY was rejected (401) - check the key and its organization.")
            except anthropic.PermissionDeniedError:
                raise SystemExit("The key lacks permission for this model or workspace (403).")
            except anthropic.NotFoundError:
                raise SystemExit(f"Model {model!r} not found for this organization (404).")
            except anthropic.RateLimitError:
                print(f"  rate limited after SDK retries: {futs[fut]} (rerun later; finished summaries are kept)",
                      flush=True)
                skipped.append(futs[fut])
                continue
            except anthropic.APIStatusError as e:
                print(f"  API error {e.status_code} for {futs[fut]} - skipped (rerun to retry)", flush=True)
                skipped.append(futs[fut])
                continue
            except anthropic.APIConnectionError:
                print(f"  connection error for {futs[fut]} - skipped (rerun to retry)", flush=True)
                skipped.append(futs[fut])
                continue
            if rec["stop_reason"] == "refusal" or not rec["summary"]:
                print(f"  no summary ({rec['stop_reason']}) for {rec['set_id']} - not saved", flush=True)
                skipped.append(rec["set_id"])
                continue
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done_n += 1
                tok[0] += rec["prompt_tokens"]
                tok[1] += rec["completion_tokens"]
                if done_n % 50 == 0 or done_n == len(todo):
                    print(f"  {done_n}/{len(todo)}  tokens in/out {tok[0]:,}/{tok[1]:,}", flush=True)
    print(f"finished: {done_n} saved, {len(skipped)} skipped", flush=True)
