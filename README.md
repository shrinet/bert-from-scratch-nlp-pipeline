# 🚀 Tokenizer + Data Pipeline for BERT (From Scratch)

This project implements the foundational components required before training a Transformer model:

## 🔹 Features

- Byte Pair Encoding (BPE) tokenizer
- Vocabulary learning via merge rules
- Subword tokenization
- Dataset for:
  - Masked Language Modeling (MLM)
  - Next Sentence Prediction (NSP)

## 🧠 Why This Matters

Before any LLM (GPT/BERT) is trained, raw text must be converted into tokens efficiently.

This project builds that pipeline from scratch.

## 📊 Example

Input:
Transformers are amazing

Naive:
['T','r','a','n','s',...]

BPE:
['Trans','form','ers','are','amazing']

## 🚀 Next

Part 2: Full BERT model and pre-training