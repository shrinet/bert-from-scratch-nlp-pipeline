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

## 🚀 Example: Inference Demo

Below is a sample run of the BERT pipeline:

<p align="center">
  <img src="assets/bert_inference_output.png" alt="BERT Inference Demo" width="700"/>
</p>

This demonstrates:
- Tokenization
- Embedding
- Transformer forward pass
- Next Sentence Prediction (NSP)

> Note: The model is not fully trained — this demo showcases the complete pipeline.

## 🚀 Next

Part 2: Full BERT model and pre-training