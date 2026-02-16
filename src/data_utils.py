import math
from functools import partial
import os
import random
import multiprocessing as mt
from pathlib import Path
from typing import Optional
from torch.utils.data import IterableDataset
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def get_dataset_files(dataset_path: Path, shuffle: bool = True) -> list[Path]:
    dataset_file_paths = []
    for root, _, filenames in os.walk(dataset_path):
        for filename in filenames:
            filepath = Path(root, filename)
            dataset_file_paths.append(filepath)
    dataset_file_paths.sort()
    if shuffle:
        random.shuffle(dataset_file_paths)
    return dataset_file_paths


def get_file_token_count(
    filepath: Path, tokenizer: Tokenizer, text_column: str, include_special_tokens: bool
):
    total_tokens = 0
    pq_file = pq.ParquetFile(filepath)
    for pq_batch in pq_file.iter_batches(batch_size=1024, columns=[text_column]):
        pq_list = pq_batch.to_pylist()
        for row in pq_list:
            encoded_row = tokenizer.encode(
                row["text"], add_special_tokens=include_special_tokens
            )
            total_tokens += len(encoded_row)
    return total_tokens


def get_file_row_count(
    filepath: Path, tokenizer: Tokenizer, max_tokens: int, text_column: str
):
    total_rows = 0
    pq_file = pq.ParquetFile(filepath)
    for pq_batch in pq_file.iter_batches(batch_size=1024, columns=[text_column]):
        pq_list = pq_batch.to_pylist()
        for row in pq_list:
            enc_row = tokenizer.encode(row["text"], add_special_tokens=True)
            enc_row_len = len(enc_row)
            # Split into chunks if the row is longer than max_tokens
            total_rows += math.ceil(enc_row_len / max_tokens)
    return total_rows


class ConcatIterableDataset(IterableDataset):
    def __init__(self, datasets: list[IterableDataset]):
        super().__init__()
        self.datasets = datasets

    def __iter__(self):
        for dataset in self.datasets:
            for el in dataset:
                yield el


class CorpusDataset(IterableDataset):
    def __init__(
        self,
        dataset_path: Path,
        text_column: str = "text",
        shuffle: bool = True,
        tokenizer: Optional[Tokenizer] = None,
        max_tokens: Optional[int] = None,
    ):
        super().__init__()
        dataset_file_paths = get_dataset_files(dataset_path, shuffle)
        self.dataset_filepaths = dataset_file_paths
        self.text_column = text_column
        self.shuffle = shuffle
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self._effective_corpus_sample_count = None
        self._corpus_token_count = None

    def __iter__(self):
        for filepath in self.dataset_filepaths:
            pq_file = pq.ParquetFile(filepath)
            for pq_batch in pq_file.iter_batches(batch_size=8192):
                pq_list = pq_batch[self.text_column].to_pylist()
                if self.shuffle:
                    random.shuffle(pq_list)
                # If a tokenizer is provided, tokenizer the output data
                if self.tokenizer:
                    for row in pq_list:
                        enc_row = self.tokenizer.encode(row)
                        enc_row_len = len(enc_row)
                        # Split into chunks if the row is longer than max_tokens
                        if self.max_tokens and len(enc_row) > self.max_tokens:
                            for i in range(0, enc_row_len, self.max_tokens):
                                yield enc_row.ids[i : i + self.max_tokens]
                        else:
                            yield enc_row.ids
                # If a tokenizer is not provided, return the raw text
                else:
                    for row in pq_list:
                        yield row

    def get_corpus_sample_count(
        self, tokenizer: Tokenizer, num_workers: Optional[int] = None
    ) -> int:
        """Compute the effective number of samples in the corpus, accounting for maximum
        token count per sample and special tokens

        Args:
        num_workers(int, optional): number of workers for computing the corpus length. Defaults to 1

        """
        if not self._effective_corpus_sample_count:
            if not num_workers:
                num_workers = 1
            with mt.Pool(processes=num_workers) as pool:
                results = pool.map(
                    partial(
                        get_file_row_count,
                        tokenizer=tokenizer,
                        max_tokens=self.max_tokens,
                        text_column=self.text_column,
                    ),
                    self.dataset_filepaths,
                )
            total_row_count = sum(results)
            self._effective_corpus_sample_count = total_row_count
        return self._effective_corpus_sample_count

    def get_corpus_token_count(
        self,
        tokenizer: Tokenizer,
        num_workers: Optional[int] = None,
        include_special_tokens: bool = False,
    ):
        if not self._corpus_token_count:
            if num_workers == None:
                num_workers = 1
            with mt.Pool(processes=num_workers) as pool:
                results = pool.map(
                    partial(
                        get_file_token_count,
                        tokenizer=tokenizer,
                        text_column=self.text_column,
                        include_special_tokens=include_special_tokens,
                    ),
                    self.dataset_filepaths,
                )
            total_token_count = sum(results)

            self._corpus_row_count = total_token_count
        return self._corpus_token_count


# from tokenizers import Tokenizer

# tokenizer = Tokenizer.from_file("tokenizer.json")
# fine_web_path = Path("/media/luksdrive2/LLMTrainingData/fineweb/10BT")
# fine_web_dataset = CorpusDataset(fine_web_path, tokenizer=tokenizer, max_tokens=1024)
# print(f"{fine_web_dataset.get_corpus_len(True):,}")
