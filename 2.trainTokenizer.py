from buildTokenizer import build_tokenizer
from loadData import load_split
from datasets import load_dataset

if __name__ == "__main__":
    tokenizer, trainer = build_tokenizer(vocab_size=8000)
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
    train_data, dev_data, test_data = load_split(ds)

    tokenizer.train_from_iterator(train_data, trainer=trainer)
    tokenizer.save("tokenizer.json")
    print("vocab size:", tokenizer.get_vocab_size())