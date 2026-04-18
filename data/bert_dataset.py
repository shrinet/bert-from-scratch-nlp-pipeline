import torch
import random
from torch.utils.data import Dataset


class BertPretrainingDataset(Dataset):
    def __init__(self, corpus, tokenizer, seq_len):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.corpus_lines = corpus

        self.items = []
        for i in range(len(self.corpus_lines) - 1):
            # IsNext
            self.items.append((self.corpus_lines[i], self.corpus_lines[i+1], 1))

            # NotNext
            rand_idx = i
            while rand_idx == i or rand_idx == i+1:
                rand_idx = random.randint(0, len(self.corpus_lines) - 1)

            self.items.append((self.corpus_lines[i], self.corpus_lines[rand_idx], 0))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        sent_a, sent_b, nsp_label = self.items[idx]

        tokens_a = [self.tokenizer.get(w, 0) for w in sent_a.strip('.').split()]
        tokens_b = [self.tokenizer.get(w, 0) for w in sent_b.strip('.').split()]

        input_ids = (
            [self.tokenizer['[CLS]']] +
            tokens_a +
            [self.tokenizer['[SEP]']] +
            tokens_b +
            [self.tokenizer['[SEP]']]
        )

        segment_ids = [0] * (len(tokens_a) + 2) + [1] * (len(tokens_b) + 1)

        input_ids_mlm, mlm_labels = self._create_mlm_data(input_ids)

        pad_len = self.seq_len - len(input_ids_mlm)
        pad_token = self.tokenizer['[PAD]']

        input_ids_mlm += [pad_token] * pad_len
        segment_ids += [pad_token] * pad_len
        mlm_labels += [-100] * pad_len

        return (
            torch.tensor(input_ids_mlm[:self.seq_len]),
            torch.tensor(segment_ids[:self.seq_len]),
            torch.tensor(mlm_labels[:self.seq_len]),
            torch.tensor(nsp_label)
        )

    def _create_mlm_data(self, input_ids):
        input_ids_mlm = list(input_ids)
        mlm_labels = [-100] * len(input_ids)

        candidate_indices = [
            i for i, token_id in enumerate(input_ids)
            if token_id not in [self.tokenizer['[CLS]'], self.tokenizer['[SEP]'], self.tokenizer['[PAD]']]
        ]

        num_to_mask = max(1, int(len(candidate_indices) * 0.15))
        random.shuffle(candidate_indices)
        indices_to_mask = candidate_indices[:num_to_mask]

        for i in indices_to_mask:
            original_token_id = input_ids[i]
            mlm_labels[i] = original_token_id

            rand = random.random()
            if rand < 0.8:
                input_ids_mlm[i] = self.tokenizer['[MASK]']
            elif rand < 0.9:
                input_ids_mlm[i] = random.choice(list(self.tokenizer.values()))
            else:
                input_ids_mlm[i] = original_token_id

        return input_ids_mlm, mlm_labels