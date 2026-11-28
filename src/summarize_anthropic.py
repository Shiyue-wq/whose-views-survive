"""Claude Haiku 5.5 backend for 05_summarize.py (Anthropic API).

Settings, fixed for the whole run:
  * model claude-haiku-5-5, the small, fast Claude model;
  * thinking disabled, so the model answers directly like a plain summarizer;
  * no temperature setting: Claude 5.x models do not accept one, so a summary is not exactly repeatable.
    Each summary is generated once and saved, and every later step reads the saved file;
  * max_tokens 1024 (the prompt asks for about 100 words, so a normal answer is never cut off).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from common import word_count

MAX_TOKENS = 1024


def make_client() -> anthropic.Anthropic:
    """Create the API client; the key is read from the ANTHROPIC_API_KEY environment variable.

    Returns:
        anthropic.Anthropic: The client. It retries rate-limit and server errors, waiting longer each time.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set: export it in the shell, then run this step again.")
    return anthropic.Anthropic(max_retries=8, timeout=120.0)


def request_kwargs(model: str, prompt: str) -> dict:
    """Build the API request for one prompt, with thinking disabled.

    Args:
        model (str): The Claude model id.
        prompt (str): The prompt text.

    Returns:
        dict: Keyword arguments for client.messages.create.
    """
    return dict(model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt}],
                thinking={"type": "disabled"})


def parse_response(response) -> tuple[str, dict]:
    """Take the summary text out of an API response and record why the model stopped.

    Args:
        response (anthropic.types.Message): The API response.

    Returns:
        tuple: The summary text (str) and a dict with stop_reason, served_model and the token counts
            (plus refusal_category if the model refused).
    """
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text").strip()
    info = dict(stop_reason=response.stop_reason, served_model=getattr(response, "model", None),
                prompt_tokens=response.usage.input_tokens, completion_tokens=response.usage.output_tokens)
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        info["refusal_category"] = getattr(details, "category", None) if details else None
    return text, info


def summarize_one(client: anthropic.Anthropic, model: str, record: dict) -> dict:
    """Ask Claude for one summary.

    Args:
        client (anthropic.Anthropic): The API client.
        model (str): The Claude model id.
        record (dict): A prompt record with `set_id` and `prompt`.

    Returns:
        dict: The summary record that is saved (one line of the output file).
    """
    start_time = time.time()
    response = client.messages.create(**request_kwargs(model, record["prompt"]))
    text, info = parse_response(response)
    return dict(set_id=record["set_id"], summarizer=model, summary=text, summary_words=word_count(text),
                seconds=round(time.time() - start_time, 2), thinking="disabled", **info)


def run_anthropic(model: str, todo: list, out_path, workers: int) -> None:
    """Summarize input sets with Claude, several requests at a time, appending each summary as it arrives.

    Args:
        model (str): The Claude model id.
        todo (list of dict): The prompt records still to summarize.
        out_path (Path): The summaries file to append to.
        workers (int): Number of parallel requests.
    """
    client = make_client()
    saved, tokens, skipped = 0, [0, 0], []
    with open(out_path, "a") as out_file, ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(summarize_one, client, model, record): record["set_id"] for record in todo}
        for future in as_completed(futures):       # results are written here, in the main thread only
            set_id = futures[future]
            try:
                summary = future.result()
            except anthropic.AuthenticationError:
                raise SystemExit("ANTHROPIC_API_KEY was rejected (401): check the key and its organization.")
            except anthropic.PermissionDeniedError:
                raise SystemExit("The key lacks permission for this model or workspace (403).")
            except anthropic.NotFoundError:
                raise SystemExit(f"Model {model!r} not found for this organization (404).")
            except anthropic.RateLimitError:
                print(f"  rate limited after retries: {set_id} (run again later; saved summaries are kept)",
                      flush=True)
                skipped.append(set_id)
                continue
            except anthropic.APIStatusError as error:
                print(f"  API error {error.status_code} for {set_id} - skipped (run again to retry)", flush=True)
                skipped.append(set_id)
                continue
            except anthropic.APIConnectionError:
                print(f"  connection error for {set_id} - skipped (run again to retry)", flush=True)
                skipped.append(set_id)
                continue
            if summary["stop_reason"] == "refusal" or not summary["summary"]:
                print(f"  no summary ({summary['stop_reason']}) for {set_id} - not saved", flush=True)
                skipped.append(set_id)
                continue
            out_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
            out_file.flush()
            saved += 1
            tokens[0] += summary["prompt_tokens"]
            tokens[1] += summary["completion_tokens"]
            if saved % 50 == 0 or saved == len(todo):
                print(f"  {saved}/{len(todo)}  tokens in/out {tokens[0]:,}/{tokens[1]:,}", flush=True)
    print(f"finished: {saved} saved, {len(skipped)} skipped", flush=True)
