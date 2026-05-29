import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset, DatasetDict
from collections import Counter
import re
from functools import lru_cache


@lru_cache(1)
def _load_dataset():
    return load_dataset("jxie/flickr8k", cache_dir="../../data")


def get_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


class SimpleTokenizer:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word2idx = {'[PAD]': 0, '[UNK]': 1}
        self.idx2word = {0: '[PAD]', 1: '[UNK]'}

    def build_vocab(self, captions):
        counter = Counter()
        for cap in captions:
            counter.update(self._tokenize(cap))
        for word, _ in counter.most_common(self.vocab_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def _tokenize(self, text):
        return re.sub(r'[^\w\s]', '', text.lower()).split()

    def encode(self, text, max_len=77):
        ids = [self.word2idx.get(t, 1) for t in self._tokenize(text)]
        if len(ids) > max_len - 1:
            ids = ids[:max_len - 1]
        ids.append(self.vocab_size - 1)
        ids += [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        tokens = []
        for i in ids:
            if i == 0:
                break
            if i == self.vocab_size - 1:
                break
            tokens.append(self.idx2word.get(i, '<UNK>'))
        return ' '.join(tokens)

    def __len__(self):
        return len(self.word2idx)


class CLIPDataset(Dataset):
    def __init__(self, split='train', img_size=224, max_len=77, tokenizer=None):
        dataset = _load_dataset()
        if isinstance(dataset, DatasetDict):
            self.dataset = dataset[split]
        else:
            self.dataset = dataset
        self.transform = get_transform(img_size)
        self.max_len = max_len
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = self.transform(sample['image'].convert('RGB'))
        cap_idx = torch.randint(0, 5, (1,)).item()
        text = self.tokenizer.encode(sample[f'caption_{cap_idx}'], self.max_len)
        return image, text


class CLIPIterableDataset(torch.utils.data.IterableDataset):
    def __init__(self, split='train', img_size=224, max_len=77, tokenizer=None):
        super().__init__()
        dataset = _load_dataset()
        if isinstance(dataset, DatasetDict):
            self.dataset = dataset[split]
        else:
            self.dataset = dataset
        self.transform = get_transform(img_size)
        self.max_len = max_len
        self.tokenizer = tokenizer

    def __iter__(self):
        for sample in self.dataset:
            image = self.transform(sample['image'].convert('RGB'))
            cap_idx = torch.randint(0, 5, (1,)).item()
            text = self.tokenizer.encode(sample[f'caption_{cap_idx}'], self.max_len)
            yield image, text


def build_tokenizer(vocab_size=1000):
    dataset = _load_dataset()
    captions = []
    splits = list(dataset.keys()) if isinstance(dataset, DatasetDict) else ['train']
    for split_name in splits:
        for sample in dataset[split_name]:
            for i in range(5):
                captions.append(sample[f'caption_{i}'])
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    tokenizer.build_vocab(captions)
    return tokenizer


def collate_fn(batch):
    images, texts = zip(*batch)
    return torch.stack(images, dim=0), torch.stack(texts, dim=0)


if __name__ == "__main__":
    tokenizer = build_tokenizer(vocab_size=1000)
    print(f'Vocabulary size: {len(tokenizer)}')
    print(f'EOS token ID: {tokenizer.vocab_size - 1}')
    print(f'Decode sample: {tokenizer.decode([2, 13, 8, 129, 2, 125, 34, 132, 999])}')

    train_dataset = CLIPDataset(split='train', tokenizer=tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True,
                              collate_fn=collate_fn, num_workers=2)
    images, texts = next(iter(train_loader))
    print(f'Image batch shape: {images.shape}')
    print(f'Text batch shape: {texts.shape}')
    print(f'Text tokens: {texts[0][:15].tolist()}')
