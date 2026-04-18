import torch

# Import YOUR implementations
from models.bert import BertModel
from models.heads import BertForPretraining
from data.bert_dataset import BertPretrainingDataset
from tokenizer.bpe_tokenizer import BPETokenizer, train_bpe


# -------------------------
# Config (match your project)
# -------------------------
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 128
DROPOUT = 0.1
SEQ_LEN = 20

device = torch.device("cpu")


# -------------------------
# Step 1 — Train tokenizer (from your BPE)
# -------------------------
corpus = [
    "patient has hypertension",
    "he is prescribed medication",
    "diabetes is a chronic disease"
]

text_data = " ".join(corpus)

vocab, merges = train_bpe(text_data, num_merges=20)
tokenizer_bpe = BPETokenizer(vocab, merges)


# -------------------------
# Step 2 — Create simple vocab mapping
# (since BPE returns tokens, map to IDs)
# -------------------------
all_tokens = list(vocab.keys())
token_to_id = {token: i for i, token in enumerate(all_tokens)}

# Add special tokens
token_to_id['[PAD]'] = len(token_to_id)
token_to_id['[CLS]'] = len(token_to_id)
token_to_id['[SEP]'] = len(token_to_id)
token_to_id['[MASK]'] = len(token_to_id)

VOCAB_SIZE = len(token_to_id)


# -------------------------
# Step 3 — Initialize model
# -------------------------
model = BertForPretraining(
    VOCAB_SIZE,
    D_MODEL,
    NUM_HEADS,
    NUM_LAYERS,
    D_FF,
    DROPOUT,
    SEQ_LEN
).to(device)

model.eval()


# -------------------------
# Step 4 — Prepare input
# -------------------------
def encode_sentence(sentence):
    tokens = tokenizer_bpe.tokenize(sentence)
    return [token_to_id.get(t, 0) for t in tokens]


text_a = "patient has hypertension"
text_b = "he is prescribed medication"

tokens_a = encode_sentence(text_a)
tokens_b = encode_sentence(text_b)

input_ids = (
    [token_to_id['[CLS]']] +
    tokens_a +
    [token_to_id['[SEP]']] +
    tokens_b +
    [token_to_id['[SEP]']]
)

segment_ids = (
    [0] * (len(tokens_a) + 2) +
    [1] * (len(tokens_b) + 1)
)

# Padding
pad_len = SEQ_LEN - len(input_ids)

input_ids += [token_to_id['[PAD]']] * pad_len
segment_ids += [0] * pad_len

input_ids = torch.tensor([input_ids])
segment_ids = torch.tensor([segment_ids])

# Dummy labels (not used in inference)
mlm_labels = torch.full_like(input_ids, -100)
nsp_label = torch.tensor([1])


# -------------------------
# Step 5 — Forward pass
# -------------------------
with torch.no_grad():
    total_loss, nsp_logits, mlm_logits = model(
        input_ids,
        segment_ids,
        mlm_labels,
        nsp_label
    )

# NSP prediction
nsp_pred = torch.argmax(nsp_logits, dim=-1).item()

print("\n=== BERT Inference Demo ===")
print("Sentence A:", text_a)
print("Sentence B:", text_b)
print("NSP Prediction (1=IsNext, 0=NotNext):", nsp_pred)