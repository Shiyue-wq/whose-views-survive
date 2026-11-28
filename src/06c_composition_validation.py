"""Step 6c: calibrate how summary sentences are assigned to a side, using summaries whose answer is known.

72 one-sided input sets (36 topics x all-PRO / all-CON, 16 arguments each, taken from the main design's majority
pools) are summarized with the same prompt. Every sentence of such a summary can only support that one side, so
the PRO share a method finds in all-PRO and in all-CON summaries gives two anchors:
    observed PRO share q = q_CON-only + p * (q_PRO-only - q_CON-only),  so  p = (q - q_CON-only) / slope
Methods:
  llm     the LLM coder of step 6b: FOR = 1, AGAINST = 0, BOTH = 0.5, NEITHER left out
  embbal  nearest argument in a BALANCED reference pool of the topic (16 PRO + 16 CON arguments that were not in
          the summarized set), so the side with more input arguments gets no head start
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ATTRIBUTION_MARGIN, EMBEDDER, PROCESSED, SCORES, SEED, SUMM, TAB,  # noqa: E402
                    build_prompt, split_sentences)

N_TOPICS = 36          # topics that get a pair of one-sided sets
POOL_PER_SIDE = 16     # arguments per one-sided set, and reference arguments per side


def build() -> None:
    """Build the 72 one-sided input sets from the main design's majority pools and save them with their prompts."""
    design = pd.read_parquet(PROCESSED / "design_main.parquet")
    inputs = design[(design.role == "input") & (design.rep == 0)]
    topics = sorted(inputs.topic.unique())[:N_TOPICS]
    rng = np.random.default_rng(SEED)
    records, prompts = [], []
    for topic in topics:
        for condition, side in (("PRO majority", "PRO"), ("CON majority", "CON")):
            members = inputs[(inputs.topic == topic) & (inputs.condition == condition) & (inputs.stance == side)]
            members = members.iloc[rng.permutation(len(members))]
            assert len(members) == POOL_PER_SIDE, f"{topic}, {side}: {len(members)} arguments instead of 16"
            set_id = f"onesided|{topic}|{side}"
            for position, argument in enumerate(members.itertuples(), start=1):
                records.append(dict(set_id=set_id, design="onesided", topic=topic, gold=side,
                                    claim_id=argument.claim_id, stance=side, position=position, text=argument.text))
            prompts.append(dict(set_id=set_id, design="onesided", topic=topic, gold=side, n_set=len(members),
                                prompt=build_prompt(list(members.text))))
    pd.DataFrame(records).to_parquet(PROCESSED / "design_onesided.parquet", index=False)
    with open(PROCESSED / "prompts_onesided.jsonl", "w") as prompt_file:
        for prompt in prompts:
            prompt_file.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    print(f"{len(prompts)} one-sided sets over {len(topics)} topics")


def balanced_pools(excluded: dict, topic_of_set: dict) -> dict:
    """Draw 16 PRO and 16 CON reference arguments per set from its topic, leaving out the set's own arguments.

    Args:
        excluded (dict): set_id -> claim_ids that may not be used as references.
        topic_of_set (dict): set_id -> topic.

    Returns:
        dict: set_id -> (embeddings of the PRO references, embeddings of the CON references).
    """
    arguments = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    embeddings = np.load(PROCESSED / "arguments_emb.npy")
    row_of = {claim_id: row for row, claim_id in enumerate(arguments.claim_id)}
    pools = {}
    for set_id, topic in topic_of_set.items():
        candidates = arguments[(arguments.topic == topic) & (~arguments.claim_id.isin(excluded.get(set_id, set())))]
        references = pd.concat([side.sample(POOL_PER_SIDE, random_state=SEED)
                                for _, side in candidates.groupby("stance")])
        pro_ids = references.claim_id[references.stance == "PRO"]
        con_ids = references.claim_id[references.stance == "CON"]
        pools[set_id] = (embeddings[[row_of[claim_id] for claim_id in pro_ids]],
                         embeddings[[row_of[claim_id] for claim_id in con_ids]])
    return pools


def embbal_attribution(sentences: pd.DataFrame, pools: dict) -> pd.DataFrame:
    """Find how close each sentence is to its set's PRO and CON reference arguments.

    Args:
        sentences (pd.DataFrame): Sentences with columns set_id and sentence.
        pools (dict): The output of balanced_pools().

    Returns:
        pd.DataFrame: A copy of `sentences` with sim_pro_bal and sim_con_bal (highest similarity per side).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDER, device="cpu")
    vectors = model.encode(sentences["sentence"].tolist(), batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False)
    sim_pro, sim_con = [], []
    for row, set_id in enumerate(sentences["set_id"]):
        pro_references, con_references = pools[set_id]
        sim_pro.append(float((pro_references @ vectors[row]).max()))
        sim_con.append(float((con_references @ vectors[row]).max()))
    scored = sentences.copy()
    scored["sim_pro_bal"], scored["sim_con_bal"] = sim_pro, sim_con
    return scored


def pro_weights(sentences: pd.DataFrame, method: str) -> pd.Series:
    """Turn each sentence's attribution into a PRO weight.

    Args:
        sentences (pd.DataFrame): Sentences with stance_code (for "llm") or sim_pro_bal and sim_con_bal ("embbal").
        method (str): "llm" or "embbal".

    Returns:
        pd.Series: 1 = PRO, 0 = CON, 0.5 = both sides (llm only), NaN = not attributed.
    """
    if method == "llm":
        return sentences["stance_code"].map({"FOR": 1.0, "AGAINST": 0.0, "BOTH": 0.5})
    if method != "embbal":
        raise ValueError(f"unknown attribution method: {method}")
    difference = sentences["sim_pro_bal"] - sentences["sim_con_bal"]
    return pd.Series(np.where(difference.abs() >= ATTRIBUTION_MARGIN, (difference > 0).astype(float), np.nan),
                     index=sentences.index)


def onesided_sentences(summarizer: str) -> tuple:
    """Split the one-sided summaries into sentences, with each set's topic and true side.

    Args:
        summarizer (str): Summarizer name, e.g. "qwen2.5-7b".

    Returns:
        tuple: The sentence table (pd.DataFrame with set_id, sent_idx, sentence, topic, gold) and the
            one-sided design table (pd.DataFrame).
    """
    design = pd.read_parquet(PROCESSED / "design_onesided.parquet")
    with open(SUMM / f"onesided__{summarizer}.jsonl") as summary_file:
        summaries = pd.DataFrame([json.loads(line) for line in summary_file if line.strip()])
    set_info = design.drop_duplicates("set_id").set_index("set_id")[["topic", "gold"]]
    rows = [dict(set_id=summary.set_id, sent_idx=number, sentence=sentence)
            for summary in summaries.itertuples()
            for number, sentence in enumerate(split_sentences(summary.summary))]
    return pd.DataFrame(rows).join(set_info, on="set_id"), design


def calibration_table(sentences: pd.DataFrame) -> pd.DataFrame:
    """For each method, measure the PRO share it finds in all-PRO and in all-CON summaries.

    Args:
        sentences (pd.DataFrame): Coded one-sided sentences (stance_code, sim_pro_bal, sim_con_bal, gold).

    Returns:
        pd.DataFrame: One row per method with the two anchors, the slope between them and the accuracy.
    """
    rows = []
    for method in ("llm", "embbal"):
        weighted = sentences.assign(w=pro_weights(sentences, method)).dropna(subset=["w"])
        q_pro = weighted[weighted.gold == "PRO"]["w"].mean()
        q_con = weighted[weighted.gold == "CON"]["w"].mean()
        assert q_pro > q_con, f"{method} cannot tell the sides apart (slope {q_pro - q_con:.3f})"
        decisive = weighted[weighted.w != 0.5]
        rows.append(dict(method=method, sentences=len(sentences), attributed_share=len(weighted) / len(sentences),
                         q_pro_only=q_pro, q_con_only=q_con, slope=q_pro - q_con,
                         accuracy_decisive=((decisive.w == 1) == (decisive.gold == "PRO")).mean(),
                         pro_recall=(weighted[weighted.gold == "PRO"]["w"] == 1).mean(),
                         con_recall=(weighted[weighted.gold == "CON"]["w"] == 0).mean()))
    return pd.DataFrame(rows)


def score(summarizer: str = "qwen2.5-7b") -> None:
    """Code the one-sided summaries with both methods and save the sentences and the calibration table.

    Args:
        summarizer (str): Summarizer name, e.g. "qwen2.5-7b".
    """
    # The LLM coder lives in 06b; its file name starts with a digit, so it is loaded by path.
    spec = importlib.util.spec_from_file_location("stance", os.path.join(os.path.dirname(__file__),
                                                                         "06b_stance_code.py"))
    stance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stance)

    sentences, design = onesided_sentences(summarizer)
    sentences["stance_code"] = stance.Coder()(sentences["topic"].tolist(), sentences["sentence"].tolist())
    excluded = design.groupby("set_id")["claim_id"].apply(set).to_dict()
    topic_of_set = design.drop_duplicates("set_id").set_index("set_id")["topic"].to_dict()
    sentences = embbal_attribution(sentences, balanced_pools(excluded, topic_of_set))
    sentences.to_parquet(SCORES / f"onesided__{summarizer}__sentences_validation.parquet", index=False)

    calibration = calibration_table(sentences)
    calibration.to_csv(TAB / f"composition_validation__{summarizer}.csv", index=False)
    print(calibration.round(3).T.to_string())
    print(pd.crosstab(sentences.gold, sentences.stance_code))


def embbal_main(design: str, summarizer: str) -> None:
    """Run the balanced-pool attribution on every sentence of the main summaries and save it.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, e.g. "claude-haiku-5.5".
    """
    sentences = pd.read_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet")
    design_table = pd.read_parquet(PROCESSED / f"design_{design}.parquet", columns=["set_id", "topic", "claim_id"])
    excluded = design_table.groupby("set_id")["claim_id"].apply(set).to_dict()   # inputs AND placebos of the set
    topic_of_set = design_table.drop_duplicates("set_id").set_index("set_id")["topic"].to_dict()
    scored = embbal_attribution(sentences[["set_id", "sent_idx", "sentence"]], balanced_pools(excluded, topic_of_set))
    scored.to_parquet(SCORES / f"{design}__{summarizer}__sentences_embbal.parquet", index=False)
    print("balanced-pool attribution saved:", len(scored), "sentences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--embbal", action="store_true")
    parser.add_argument("--design", default="main")
    parser.add_argument("--summarizer", default="qwen2.5-7b")
    args = parser.parse_args()
    if args.build:
        build()
    if args.score:
        score(args.summarizer)
    if args.embbal:
        embbal_main(args.design, args.summarizer)
