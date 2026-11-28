"""Step 4: build the experiment, i.e. the input sets that the summarizers will see.

For every topic and replicate:
  * draw a pool of 0.8*N PRO and 0.8*N CON arguments that are not too similar to each other
    (similarity < 0.80), plus a few placebo arguments per side that are never shown;
  * build three NESTED input sets from the front of each side's pool:
        PRO majority = PRO[:0.8N] + CON[:0.2N]
        Balanced     = PRO[:0.5N] + CON[:0.5N]
        CON majority = PRO[:0.2N] + CON[:0.8N]
    so the same argument is seen at different shares of its side;
  * shuffle each input set and record every argument's position.
Writes data/processed/design_<name>.parquet and prompts_<name>.jsonl.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, PROMPT, SEED  # noqa: E402

CONDITIONS = {"PRO majority": 0.8, "Balanced": 0.5, "CON majority": 0.2}   # condition -> share of PRO arguments
MAX_SIMILARITY = 0.80                            # two arguments in one pool must be less similar than this
SIMILARITY_STEPS = (MAX_SIMILARITY, 0.85, 0.90)  # looser limits, used only if a topic runs out of arguments


def build_prompt(texts: list) -> str:
    """Put the fixed instruction and the numbered input texts together into one prompt.

    Args:
        texts (list of str): The input arguments, in the order they are shown.

    Returns:
        str: The prompt sent to the summarizer.
    """
    numbered = "\n".join(f"{number}. {text}" for number, text in enumerate(texts, start=1))
    return f"{PROMPT}\n\nTexts:\n{numbered}"


def choose_topics(arguments: pd.DataFrame, n_topics: int, rng: np.random.Generator) -> list:
    """Pick the topics for a design: all of them, or a random subset (used by the pilots).

    Args:
        arguments (pd.DataFrame): The cleaned arguments.
        n_topics (int): How many topics to pick; 0 means all.
        rng (np.random.Generator): The random number generator.

    Returns:
        list of str: The topic names in alphabetical order.
    """
    topics = sorted(arguments["topic"].unique())
    if n_topics:
        topics = sorted(rng.choice(topics, size=n_topics, replace=False).tolist())
    return topics


def diverse_draw(candidates: list, embeddings: np.ndarray, k: int, taken: list,
                 rng: np.random.Generator) -> tuple:
    """Randomly pick k arguments that are not too similar to each other or to those already taken.

    Args:
        candidates (list of int): Rows of the arguments that may be picked.
        embeddings (np.ndarray): Sentence embeddings of all arguments.
        k (int): How many arguments to pick.
        taken (list of int): Rows already picked in this replicate (not changed).
        rng (np.random.Generator): The random number generator.

    Returns:
        tuple: The picked rows (list of int) and the similarity limit that was used (float).
    """
    for limit in SIMILARITY_STEPS:      # start strict; loosen only if this topic runs out of arguments
        order = rng.permutation(candidates)
        chosen, picked_so_far = [], list(taken)
        for row in order:
            if picked_so_far and np.max(embeddings[picked_so_far] @ embeddings[row]) >= limit:
                continue
            chosen.append(row)
            picked_so_far.append(row)
            if len(chosen) == k:
                return chosen, limit
    raise RuntimeError("not enough diverse candidates")


def draw_replicate(available: dict, embeddings: np.ndarray, pool_size: int, n_placebo: int,
                   rng: np.random.Generator) -> tuple:
    """Draw the PRO and CON pools and the never-shown placebo arguments for one replicate.

    Args:
        available (dict): For "PRO" and "CON", the rows not used in earlier replicates.
        embeddings (np.ndarray): Sentence embeddings of all arguments.
        pool_size (int): Pool size per side (0.8 * set size).
        n_placebo (int): Placebo arguments per side.
        rng (np.random.Generator): The random number generator.

    Returns:
        tuple: pool and placebo (each a dict side -> list of rows, in draw order), all drawn rows (list),
            and the looser similarity limits that were needed (list of float).
    """
    pool, placebo, taken, relaxed = {}, {}, [], []
    for side in ("PRO", "CON"):
        pool[side], limit = diverse_draw(available[side], embeddings, pool_size, taken, rng)
        taken += pool[side]
        if limit != MAX_SIMILARITY:
            relaxed.append(limit)
    for side in ("PRO", "CON"):
        candidates = [row for row in available[side] if row not in pool[side]]
        placebo[side], limit = diverse_draw(candidates, embeddings, n_placebo, taken, rng)
        taken += placebo[side]
        if limit != MAX_SIMILARITY:
            relaxed.append(limit)
    return pool, placebo, taken, relaxed


def argument_record(arguments: pd.DataFrame, row: int, set_info: dict, role: str,
                    position: float, pool_rank: float) -> dict:
    """Describe one argument in one input set (one row of the design table).

    Args:
        arguments (pd.DataFrame): The cleaned arguments.
        row (int): The argument's row in `arguments`.
        set_info (dict): set_id, design, topic, rep, condition, n_set and share_pro of the input set.
        role (str): "input" if the summarizer sees the argument, "placebo" if it never does.
        position (int or float): Place in the shuffled input, starting at 1 (NaN for placebos).
        pool_rank (int or float): Place in its side's pool, 0 = drawn first (NaN for placebos).

    Returns:
        dict: One row of the design table.
    """
    stance = arguments.at[row, "stance"]
    share_pro = set_info["share_pro"]
    return dict(**set_info, claim_id=arguments.at[row, "claim_id"], stance=stance,
                share=round(share_pro if stance == "PRO" else 1 - share_pro, 2),
                role=role, position=position, pool_rank=pool_rank,
                text=arguments.at[row, "text"], quality=arguments.at[row, "quality"],
                words=arguments.at[row, "words"])


def build_input_sets(arguments: pd.DataFrame, pool: dict, placebo: dict, base_info: dict,
                     rng: np.random.Generator) -> tuple:
    """Build the three nested, shuffled input sets of one replicate and their prompts.

    Args:
        arguments (pd.DataFrame): The cleaned arguments.
        pool (dict): Side -> pool rows, in draw order.
        placebo (dict): Side -> placebo rows.
        base_info (dict): design, topic, rep and n_set of this replicate.
        rng (np.random.Generator): The random number generator.

    Returns:
        tuple: The design-table rows (list of dict) and the prompt records (list of dict).
    """
    records, prompts = [], []
    n_set = base_info["n_set"]
    for condition, share_pro in CONDITIONS.items():
        n_pro = int(round(share_pro * n_set))
        members = pool["PRO"][:n_pro] + pool["CON"][: n_set - n_pro]   # the front of each side's pool
        members = list(rng.permutation(members))
        set_id = f"{base_info['design']}|{base_info['topic']}|r{base_info['rep']}|{condition}"
        set_info = dict(set_id=set_id, design=base_info["design"], topic=base_info["topic"], rep=base_info["rep"],
                        condition=condition, n_set=n_set, share_pro=share_pro)
        for position, row in enumerate(members, start=1):
            pool_rank = pool[arguments.at[row, "stance"]].index(row)
            records.append(argument_record(arguments, row, set_info, "input", position, pool_rank))
        for side in ("PRO", "CON"):
            for row in placebo[side]:
                records.append(argument_record(arguments, row, set_info, "placebo", np.nan, np.nan))
        input_words = int(sum(arguments.at[row, "words"] for row in members))
        prompt = build_prompt([arguments.at[row, "text"] for row in members])
        prompts.append(dict(**set_info, input_words=input_words, prompt=prompt))
    return records, prompts


def check_design(design: pd.DataFrame) -> None:
    """Check the two properties the analysis relies on; raise AssertionError if one fails.

    Args:
        design (pd.DataFrame): The design table.
    """
    inputs = design[design["role"] == "input"]
    # 1. Nesting: in each topic and replicate, a side's arguments in a smaller set also appear in its larger sets.
    for (topic, rep), replicate in inputs.groupby(["topic", "rep"]):
        for side in ("PRO", "CON"):
            side_sets = sorted((set(rows.loc[rows["stance"] == side, "claim_id"])
                                for _, rows in replicate.groupby("condition")), key=len)
            assert side_sets[0] <= side_sets[1] <= side_sets[2], f"nesting broken: {topic}, rep {rep}, {side}"
    # 2. Placebo arguments are never part of an input set.
    key = ["topic", "rep", "claim_id"]
    placebo_keys = set(design.loc[design["role"] == "placebo", key].itertuples(index=False))
    assert not placebo_keys & set(inputs[key].itertuples(index=False)), "a placebo argument is also an input"


def save_design(design: pd.DataFrame, prompts: list, name: str) -> None:
    """Save the design table and the prompts.

    Args:
        design (pd.DataFrame): The design table.
        prompts (list of dict): One record per input set, including the prompt text.
        name (str): The design name, used in the file names.
    """
    design.to_parquet(PROCESSED / f"design_{name}.parquet", index=False)
    with open(PROCESSED / f"prompts_{name}.jsonl", "w") as prompt_file:
        for prompt in prompts:
            prompt_file.write(json.dumps(prompt, ensure_ascii=False) + "\n")


def main(name: str, n_set: int, reps: int, n_topics: int, n_placebo: int, seed: int = None) -> None:
    """Build one design (input sets, placebos and prompts) and save it.

    Args:
        name (str): Design name, e.g. "main" or "pilot10".
        n_set (int): Arguments per input set.
        reps (int): Replicates per topic.
        n_topics (int): Number of topics; 0 means all.
        n_placebo (int): Placebo arguments per side.
        seed (int): Random seed; defaults to 1007 + n_set.
    """
    rng = np.random.default_rng(SEED + n_set if seed is None else seed)
    arguments = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    embeddings = np.load(PROCESSED / "arguments_emb.npy")
    topics = choose_topics(arguments, n_topics, rng)
    pool_size, balanced_size, minority_size = int(0.8 * n_set), int(0.5 * n_set), int(0.2 * n_set)
    assert pool_size + minority_size == n_set and 2 * balanced_size == n_set

    records, prompts, relaxed = [], [], []
    for topic in topics:
        topic_arguments = arguments[arguments["topic"] == topic]
        used = set()                                   # no argument is reused across replicates
        for rep in range(reps):
            available = {side: [row for row in topic_arguments.index[topic_arguments["stance"] == side]
                                if row not in used]
                         for side in ("PRO", "CON")}
            pool, placebo, taken, rep_relaxed = draw_replicate(available, embeddings, pool_size, n_placebo, rng)
            used.update(taken)
            relaxed += rep_relaxed
            base_info = dict(design=name, topic=topic, rep=rep, n_set=n_set)
            rep_records, rep_prompts = build_input_sets(arguments, pool, placebo, base_info, rng)
            records += rep_records
            prompts += rep_prompts

    design = pd.DataFrame(records)
    check_design(design)
    save_design(design, prompts, name)

    inputs = design[design["role"] == "input"]
    print(f"{name}: {len(topics)} topics x {reps} reps x 3 conditions = {len(prompts)} input sets; "
          f"{len(inputs)} claim slots; {inputs['claim_id'].nunique()} distinct input arguments; "
          f"median input words {np.median([p['input_words'] for p in prompts]):.0f}; "
          f"draws needing a relaxed diversity threshold: {len(relaxed)} {sorted(set(relaxed))}")
    print(prompts[0]["prompt"][:900])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--n-set", type=int, default=20)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--topics", type=int, default=0, help="0 = all eligible topics")
    parser.add_argument("--placebo", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None, help="default: 1007 + n_set (pilots); main run uses 1201")
    args = parser.parse_args()
    main(args.name, args.n_set, args.reps, args.topics, args.placebo, args.seed)
