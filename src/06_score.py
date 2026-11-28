"""Step 6: score how well each summary keeps each argument.

For every (summary, argument) pair, covering the input arguments and the never-shown placebo arguments:
  r_nli         probability that the summary entails the argument (DeBERTa-v3-large NLI; the main measure)
  c_nli         probability that the summary contradicts the argument
  r_nli_robust  the same entailment probability from a second NLI model (RoBERTa-large-MNLI)
  cos_sent      the highest embedding similarity between the argument and any summary sentence
Each summary sentence is also matched to its closest input argument (used for the summary's composition).
Writes outputs/scores/<design>__<summarizer>__{claims,sentences,summaries}.parquet.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMBEDDER, NLI_PRIMARY, NLI_ROBUST, PROCESSED, SCORES, SUMM, device, split_sentences  # noqa: E402

SET_COLUMNS = ["design", "topic", "rep", "condition", "n_set", "share_pro"]   # copied into the summary table


class NLI:
    """A natural-language-inference model that scores (premise, hypothesis) pairs."""

    def __init__(self, name: str, batch_size: int = 32):
        """Load the model and find which of its outputs mean "entailment" and "contradiction".

        Args:
            name (str): The model on Hugging Face.
            batch_size (int): How many pairs to score at once.
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device, self.batch_size = torch, device(), batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        labels = {index: label.lower() for index, label in self.model.config.id2label.items()}
        entailment = [index for index, label in labels.items() if label.startswith("entail")]
        contradiction = [index for index, label in labels.items() if label.startswith("contra")]
        assert len(entailment) == 1 and len(contradiction) == 1, f"unexpected NLI labels: {labels}"
        self.entailment_column, self.contradiction_column = entailment[0], contradiction[0]

    def __call__(self, premises: list, hypotheses: list) -> np.ndarray:
        """Score each (premise, hypothesis) pair.

        Args:
            premises (list of str): The texts that might support the hypotheses (here: summaries).
            hypotheses (list of str): The statements to check (here: arguments).

        Returns:
            np.ndarray: One row per pair: probability of entailment, then of contradiction.
        """
        torch = self.torch
        probs = np.zeros((len(premises), 2), dtype=np.float32)
        # Score pairs of similar length together, so each batch needs little padding.
        order = np.argsort([len(premise) + len(hypothesis) for premise, hypothesis in zip(premises, hypotheses)])
        for start in range(0, len(premises), self.batch_size):
            rows = order[start: start + self.batch_size]
            encoded = self.tokenizer([premises[j] for j in rows], [hypotheses[j] for j in rows], truncation=True,
                                     max_length=512, padding=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                batch_probs = torch.softmax(self.model(**encoded).logits.float(), dim=-1).cpu().numpy()
            probs[rows, 0] = batch_probs[:, self.entailment_column]
            probs[rows, 1] = batch_probs[:, self.contradiction_column]
        return probs


def load_inputs(design: str, summarizer: str) -> tuple:
    """Load the design table and the summaries, keeping only the input sets that have a summary.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, e.g. "claude-haiku-5.5".

    Returns:
        tuple: The argument-summary pairs (pd.DataFrame, one row per argument in a set) and the summaries
            (pd.DataFrame, one row per set; if a set was summarized twice, the last summary is kept).
    """
    claims = pd.read_parquet(PROCESSED / f"design_{design}.parquet")
    with open(SUMM / f"{design}__{summarizer}.jsonl") as summary_file:
        summaries = pd.DataFrame([json.loads(line) for line in summary_file if line.strip()])
    summaries = summaries.drop_duplicates("set_id", keep="last")
    claims = claims[claims["set_id"].isin(summaries["set_id"])].reset_index(drop=True)
    return claims, summaries


def sentence_table(summary_text: pd.Series) -> pd.DataFrame:
    """Split every summary into sentences.

    Args:
        summary_text (pd.Series): The summary text, indexed by set_id.

    Returns:
        pd.DataFrame: One row per sentence, with set_id, sent_idx (0 = first sentence) and sentence.
    """
    rows = [dict(set_id=set_id, sent_idx=number, sentence=sentence)
            for set_id, text in summary_text.items()
            for number, sentence in enumerate(split_sentences(text))]
    return pd.DataFrame(rows)


def add_nli_scores(claims: pd.DataFrame, summary_text: pd.Series, robust: bool) -> pd.DataFrame:
    """Add the NLI scores: the whole summary is the premise and the argument is the hypothesis.

    Args:
        claims (pd.DataFrame): The argument-summary pairs.
        summary_text (pd.Series): The summary text, indexed by set_id.
        robust (bool): Also score with the second NLI model.

    Returns:
        pd.DataFrame: `claims` with the columns r_nli and c_nli (and r_nli_robust) added.
    """
    start_time = time.time()
    premises = claims["set_id"].map(summary_text).tolist()
    hypotheses = claims["text"].tolist()
    nli = NLI(NLI_PRIMARY)
    probs = nli(premises, hypotheses)
    claims["r_nli"], claims["c_nli"] = probs[:, 0], probs[:, 1]
    del nli                                         # free the memory before loading the second model
    print(f"  whole-summary NLI done ({time.time() - start_time:.0f}s)", flush=True)
    if robust:
        nli_robust = NLI(NLI_ROBUST)
        claims["r_nli_robust"] = nli_robust(premises, hypotheses)[:, 0]
        del nli_robust
        print(f"  robustness NLI done ({time.time() - start_time:.0f}s)", flush=True)
    return claims


def attribute_sentences(claims: pd.DataFrame, sentence_vectors: np.ndarray, claim_vectors: dict,
                        sentence_rows: dict) -> pd.DataFrame:
    """Match every summary sentence to the most similar input argument of its input set.

    Args:
        claims (pd.DataFrame): The argument-summary pairs.
        sentence_vectors (np.ndarray): One embedding per sentence, in the order of the sentence table.
        claim_vectors (dict): claim_id -> embedding of the argument.
        sentence_rows (dict): set_id -> rows of that summary's sentences in the sentence table.

    Returns:
        pd.DataFrame: Indexed by sentence row, with best_claim, best_sim, best_stance and the best
            similarity to a PRO (sim_pro) and to a CON (sim_con) argument (-1 if the set has none).
    """
    records = []
    for set_id, set_claims in claims[claims["role"] == "input"].groupby("set_id"):
        vectors = np.stack([claim_vectors[claim_id] for claim_id in set_claims["claim_id"]])
        stances = set_claims["stance"].values
        for row in sentence_rows[set_id]:
            similarity = vectors @ sentence_vectors[row]
            best = int(np.argmax(similarity))
            sim_pro = similarity[stances == "PRO"].max() if (stances == "PRO").any() else -1
            sim_con = similarity[stances == "CON"].max() if (stances == "CON").any() else -1
            records.append(dict(row=row, best_claim=set_claims["claim_id"].values[best],
                                best_sim=float(similarity[best]), best_stance=stances[best],
                                sim_pro=float(sim_pro), sim_con=float(sim_con)))
    return pd.DataFrame(records).set_index("row")


def add_embedding_scores(claims: pd.DataFrame, sentences: pd.DataFrame) -> tuple:
    """Add the embedding similarity of each pair and match each summary sentence to an input argument.

    Args:
        claims (pd.DataFrame): The argument-summary pairs.
        sentences (pd.DataFrame): The sentence table.

    Returns:
        tuple: `claims` with cos_sent added, and `sentences` with the matching columns and n_words added.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDER, device=device())
    claim_text = claims.drop_duplicates("claim_id").set_index("claim_id")["text"]
    claim_vectors = dict(zip(claim_text.index,
                             model.encode(claim_text.tolist(), batch_size=128, normalize_embeddings=True)))
    sentence_vectors = model.encode(sentences["sentence"].tolist(), batch_size=128, normalize_embeddings=True)
    sentence_rows = sentences.groupby("set_id").indices
    claims["cos_sent"] = [float(np.max(sentence_vectors[sentence_rows[set_id]] @ claim_vectors[claim_id]))
                          for set_id, claim_id in zip(claims["set_id"], claims["claim_id"])]
    sentences = sentences.join(attribute_sentences(claims, sentence_vectors, claim_vectors, sentence_rows))
    sentences["n_words"] = sentences["sentence"].str.split().str.len()
    return claims, sentences


def save_tables(claims: pd.DataFrame, sentences: pd.DataFrame, summaries: pd.DataFrame,
                design: str, summarizer: str) -> None:
    """Save the summary, sentence and argument-summary tables.

    Args:
        claims (pd.DataFrame): The scored argument-summary pairs.
        sentences (pd.DataFrame): The sentence table with the matching columns.
        summaries (pd.DataFrame): The summaries, one row per input set.
        design (str): Design name, used in the file names.
        summarizer (str): Summarizer name, used in the file names.
    """
    score_columns = [column for column in ["r_nli", "c_nli", "r_nli_robust", "cos_sent"] if column in claims]
    assert claims[score_columns].notna().all().all(), "some argument-summary pairs have no score"
    set_info = claims.drop_duplicates("set_id").set_index("set_id")[SET_COLUMNS]
    summary_table = summaries.set_index("set_id").join(set_info)
    summary_table["n_sentences"] = sentences.groupby("set_id").size()
    summary_table.reset_index().to_parquet(SCORES / f"{design}__{summarizer}__summaries.parquet", index=False)
    sentences.to_parquet(SCORES / f"{design}__{summarizer}__sentences.parquet", index=False)
    claims["summarizer"] = summarizer
    claims.to_parquet(SCORES / f"{design}__{summarizer}__claims.parquet", index=False)


def main(design: str, summarizer: str, robust: bool, light: bool = False) -> None:
    """Score every argument-summary pair of one design and summarizer, and save the three tables.

    Args:
        design (str): Design name, e.g. "main".
        summarizer (str): Summarizer name, e.g. "claude-haiku-5.5".
        robust (bool): Also score with the second NLI model.
        light (bool): Only the main NLI model and the embeddings (used for the third summarizer).
    """
    start_time = time.time()
    claims, summaries = load_inputs(design, summarizer)
    summary_text = summaries.set_index("set_id")["summary"]
    print(f"{design}/{summarizer}: {len(summaries)} summaries, {len(claims)} argument-summary pairs", flush=True)

    sentences = sentence_table(summary_text)
    claims = add_nli_scores(claims, summary_text, robust and not light)
    claims, sentences = add_embedding_scores(claims, sentences)
    save_tables(claims, sentences, summaries, design, summarizer)

    score_columns = [column for column in ["r_nli", "cos_sent", "r_nli_robust"] if column in claims]
    print(claims.groupby("role")[score_columns].mean().round(3).to_string())
    print(f"done in {time.time() - start_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", required=True)
    parser.add_argument("--summarizer", default="qwen2.5-7b")
    parser.add_argument("--no-robust", action="store_true")
    parser.add_argument("--light", action="store_true", help="whole-summary NLI + embeddings only (third summarizer)")
    args = parser.parse_args()
    main(args.design, args.summarizer, not args.no_robust, args.light)
