from datasets import load_dataset

TRAIN_FRACTION = 0.9
DEV_FRACTION = 0.05
TEST_FRACTION = 0.05

def load_split(dataset, train_frac=TRAIN_FRACTION, dev_frac=DEV_FRACTION):
    lines = dataset["train"]["text"]
    train = lines[:int(len(lines) * train_frac)]
    dev = lines[int(len(lines) * train_frac):int(len(lines) * (train_frac + dev_frac))]
    test = lines[int(len(lines) * (train_frac + dev_frac)):]
    return train, dev, test