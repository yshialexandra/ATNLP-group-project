import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast

from buildTokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN
from loadData import load_split


def load_tokenizer(path="tokenizer.json"):
    return PreTrainedTokenizerFast(
        tokenizer_file=path, bos_token=BOS_TOKEN, eos_token=EOS_TOKEN, pad_token=PAD_TOKEN
    )


def concat_lines(lines, tokenizer):
    lines = [line for line in lines if line.strip()]  # drop empty lines
    ids = tokenizer(lines, add_special_tokens=False)["input_ids"]
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    stream = []
    for line_ids in ids:
        stream.append(bos)
        stream.extend(line_ids)
        stream.append(eos)
    return torch.tensor(stream, dtype=torch.long)


class PackedLMDataset(Dataset):
    def __init__(self, stream, seq_len):
        self.stream = stream
        self.seq_len = seq_len
        self.n_blocks = (len(stream) - 1) // seq_len
        if self.n_blocks == 0:
            raise ValueError(f"token stream ({len(stream)}) is shorter than seq_len + 1 ({seq_len + 1})")

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        start = idx * self.seq_len
        return {
            "input_ids": self.stream[start : start + self.seq_len],
            "labels": self.stream[start + 1 : start + self.seq_len + 1],
        }


def load_data(dataset, tokenizer, max_sequence_length=256, batch_size=32):
    train, dev, test = load_split(dataset)

    def make_loader(lines, shuffle, drop_last):
        ds = PackedLMDataset(concat_lines(lines, tokenizer), max_sequence_length)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)

    return (
        make_loader(train, shuffle=True, drop_last=True),
        make_loader(dev, shuffle=False, drop_last=False),
        make_loader(test, shuffle=False, drop_last=False),
    )
