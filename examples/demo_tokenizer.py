from tokenizer.bpe_tokenizer import train_bpe, BPETokenizer

text = "transformers are amazing models transformers are powerful"

# Train BPE
vocab, merges = train_bpe(text, num_merges=20)

tokenizer = BPETokenizer(vocab, merges)

# Test
test_text = "transformers are amazing"
tokens = tokenizer.tokenize(test_text)

print("Input:", test_text)
print("Token IDs:", tokens)