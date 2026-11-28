"""Step 6b: code which side each summary sentence argues for, using an LLM (Qwen2.5-7B through MLX).

NLI is too strict for this (a sentence that merges three arguments entails none of them), so the model is shown
both sides of the debate and answers FOR / AGAINST / BOTH / NEITHER. The coder is first validated on 500
held-out arguments whose stance is known.
Writes outputs/scores/<design>__<summarizer>__sentences_stance.parquet and
outputs/tables/stance_coder_validation.csv and stance_coder_confusion.csv.
"""
import argparse
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROCESSED, SCORES, SEED, SUMMARIZERS, TAB  # noqa: E402

CODER = "qwen2.5-7b"
EMBEDDING_MARGIN = 0.03   # the embedding attribution is undecided if the two sides are closer than this

# Prompt v3, chosen on the validation set (asking FOR/AGAINST the topic scored 66%, a second version 80%):
# both sides are written out as A and B, and which side is A alternates between sentences.
TEMPLATE = (
    "Two sides of a debate:\n"
    'A: "{side_a}."\n'
    'B: "{side_b}."\n\n'
    'Sentence from a summary of the debate: "{sentence}"\n\n'
    "Which side does this sentence give a reason for? Answer with one word: A (a reason for side A), "
    "B (a reason for side B), BOTH (reasons for both sides), or NEITHER (no reason, e.g. an introduction "
    "or a neutral overview)."
)


def negate(topic: str) -> str:
    """Turn a debate topic into its opposite, e.g. "We should ban X" -> "We should not ban X".

    Args:
        topic (str): The topic proposition.

    Returns:
        str: The opposite proposition, without a final full stop.
    """
    proposition = topic.strip().rstrip(".")
    for positive, negative in ((" should be ", " should not be "), ("We should ", "We should not "),
                               (" brings more harm than good", " does not bring more harm than good"),
                               (" bring more harm than good", " do not bring more harm than good")):
        if positive in proposition:
            return proposition.replace(positive, negative, 1)
    return "It is not the case that " + proposition[0].lower() + proposition[1:]


def swap_sides(sentence: str) -> bool:
    """Decide whether the opposite side is shown as side A (always the same answer for the same sentence).

    Args:
        sentence (str): The sentence to be coded.

    Returns:
        bool: True for about half of all sentences, chosen by a checksum of the text.
    """
    return zlib.crc32(sentence.encode("utf-8")) % 2 == 1


def build_question(topic: str, sentence: str) -> tuple:
    """Write the question about one sentence.

    Args:
        topic (str): The debate topic.
        sentence (str): The sentence to be coded.

    Returns:
        tuple: The question text (str) and whether the sides were swapped (bool).
    """
    swapped = swap_sides(sentence)
    proposition = topic.strip().rstrip(".")
    side_a, side_b = (negate(topic), proposition) if swapped else (proposition, negate(topic))
    return TEMPLATE.format(side_a=side_a, side_b=side_b, sentence=sentence), swapped


def parse_answer(text: str, swapped: bool) -> str:
    """Turn the model's answer into a stance code.

    Args:
        text (str): The model's answer, e.g. "A", "b.", "BOTH".
        swapped (bool): Whether side A was the opposite of the topic.

    Returns:
        str: "FOR", "AGAINST", "BOTH", "NEITHER", or "UNPARSED" if the answer is none of these.
    """
    words = text.strip().upper().replace(".", " ").replace(":", " ").replace(")", " ").split()
    first = words[0] if words else ""
    if first == "A":
        return "AGAINST" if swapped else "FOR"
    if first == "B":
        return "FOR" if swapped else "AGAINST"
    if first.startswith("BOTH"):
        return "BOTH"
    if first.startswith("NEITHER"):
        return "NEITHER"
    return "UNPARSED"


class Coder:
    """The LLM stance coder: shows both sides of a debate and asks which one a sentence supports."""

    def __init__(self, key: str = CODER, batch_size: int = 16):
        """Load the model.

        Args:
            key (str): The model's name in common.SUMMARIZERS.
            batch_size (int): How many sentences to code at once.
        """
        from mlx_lm import load

        self.model, self.tokenizer = load(SUMMARIZERS[key]["model"])
        self.batch_size = batch_size

    def __call__(self, topics: list, sentences: list) -> list:
        """Code each sentence.

        Args:
            topics (list of str): The debate topic of each sentence.
            sentences (list of str): The sentences to code.

        Returns:
            list of str: One stance code per sentence (see parse_answer).
        """
        from mlx_lm import batch_generate

        codes = []
        for start in range(0, len(sentences), self.batch_size):
            batch = zip(topics[start: start + self.batch_size], sentences[start: start + self.batch_size])
            token_ids, swaps = [], []
            for topic, sentence in batch:
                question, swapped = build_question(topic, sentence)
                tokens = self.tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                                            add_generation_prompt=True, tokenize=True)
                token_ids.append(tokens["input_ids"] if isinstance(tokens, dict) else list(tokens))
                swaps.append(swapped)
            result = batch_generate(self.model, self.tokenizer, token_ids, max_tokens=4)
            codes += [parse_answer(text, swapped) for text, swapped in zip(result.texts, swaps)]
            if (start // self.batch_size) % 20 == 0:
                print(f"  coded {min(start + self.batch_size, len(sentences))}/{len(sentences)}", flush=True)
        return codes


def held_out_sample(arguments: pd.DataFrame, n_per_side: int) -> pd.DataFrame:
    """Draw arguments with a known stance that were never part of any design, n per side.

    Args:
        arguments (pd.DataFrame): The cleaned arguments.
        n_per_side (int): How many PRO and how many CON arguments to draw.

    Returns:
        pd.DataFrame: The drawn arguments.
    """
    used = set()
    for design_file in PROCESSED.glob("design_*.parquet"):
        used |= set(pd.read_parquet(design_file, columns=["claim_id"])["claim_id"])
    pool = arguments[~arguments["claim_id"].isin(used)]
    rng = np.random.default_rng(SEED)
    return pd.concat([side.sample(n_per_side, random_state=int(rng.integers(1e9)))
                      for _, side in pool.groupby("stance")])


def coder_accuracy(sample: pd.DataFrame) -> tuple:
    """Measure how often the LLM coder's answer matches the known stance.

    Args:
        sample (pd.DataFrame): Validation arguments with columns `stance` and `coded`.

    Returns:
        tuple: A dict of accuracy figures and the confusion table (known stance x coded answer).
    """
    sample["gold"] = sample["stance"].map({"PRO": "FOR", "CON": "AGAINST"})
    decisive = sample[sample["coded"].isin(["FOR", "AGAINST"])]
    figures = dict(n=len(sample), accuracy=(sample["coded"] == sample["gold"]).mean(),
                   decisive_share=len(decisive) / len(sample),
                   accuracy_when_decisive=(decisive["coded"] == decisive["gold"]).mean(),
                   for_recall=(sample.query("gold=='FOR'")["coded"] == "FOR").mean(),
                   against_recall=(sample.query("gold=='AGAINST'")["coded"] == "AGAINST").mean())
    return figures, pd.crosstab(sample["gold"], sample["coded"])


def embedding_accuracy(sample: pd.DataFrame, arguments: pd.DataFrame) -> dict:
    """Measure the simpler embedding attribution on the same arguments, for comparison.

    Each argument gets the side of its most similar reference argument (16 PRO and 16 CON from the same topic).

    Args:
        sample (pd.DataFrame): The validation arguments.
        arguments (pd.DataFrame): All cleaned arguments (the references are drawn from them).

    Returns:
        dict: emb_accuracy, emb_decisive_share and emb_accuracy_when_decisive.
    """
    embeddings = np.load(PROCESSED / "arguments_emb.npy")
    row_of = {claim_id: row for row, claim_id in enumerate(arguments["claim_id"])}
    hits, decided = [], []
    for _, item in sample.iterrows():
        references = arguments[(arguments.topic == item.topic) & (arguments.claim_id != item.claim_id)]
        references = pd.concat([side.sample(16, random_state=SEED) for _, side in references.groupby("stance")])
        reference_vectors = embeddings[[row_of[claim_id] for claim_id in references.claim_id]]
        similarity = reference_vectors @ embeddings[row_of[item.claim_id]]
        best_pro = similarity[(references.stance == "PRO").values].max()
        best_con = similarity[(references.stance == "CON").values].max()
        if abs(best_pro - best_con) < EMBEDDING_MARGIN:
            decided.append(False)
            hits.append(False)
        else:
            decided.append(True)
            hits.append(("PRO" if best_pro > best_con else "CON") == item.stance)
    return dict(emb_accuracy=float(np.mean(hits)), emb_decisive_share=float(np.mean(decided)),
                emb_accuracy_when_decisive=float(np.sum(hits) / max(np.sum(decided), 1)))


def validate(n_per_side: int = 250) -> None:
    """Validate the LLM coder (and the embedding attribution) on held-out arguments with a known stance.

    Args:
        n_per_side (int): Validation arguments per side.
    """
    arguments = pd.read_parquet(PROCESSED / "arguments_clean.parquet")
    sample = held_out_sample(arguments, n_per_side)
    sample["coded"] = Coder()(sample["topic"].tolist(), sample["text"].tolist())
    figures, confusion = coder_accuracy(sample)
    print(confusion)
    figures.update(embedding_accuracy(sample, arguments))
    figures["prompt_version"] = "v3"
    result = pd.DataFrame([figures])
    result.to_csv(TAB / "stance_coder_validation.csv", index=False)
    confusion.to_csv(TAB / "stance_coder_confusion.csv")
    print(result.round(3).T.to_string())


def code_summaries(design: str, summarizer: str) -> None:
    """Code every summary sentence of one design and summarizer, and save the sentence table.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, e.g. "qwen2.5-7b".
    """
    sentences = pd.read_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet")
    topics = pd.read_parquet(PROCESSED / f"design_{design}.parquet", columns=["set_id", "topic"])
    sentences = sentences.merge(topics.drop_duplicates("set_id"), on="set_id", how="left")
    sentences["stance_code"] = Coder()(sentences["topic"].tolist(), sentences["sentence"].tolist())
    sentences.to_parquet(SCORES / f"{design}__{summarizer}__sentences_stance.parquet", index=False)
    print(sentences["stance_code"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--design", default="main")
    parser.add_argument("--summarizer", default="qwen2.5-7b")
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        code_summaries(args.design, args.summarizer)
