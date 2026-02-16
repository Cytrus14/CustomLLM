# A small LLM built from the ground up (WIP)

This repository contains the work-in-progress code necessary to pretrain a small (~150 million parameter) LLM. Key features:

* Grouped Query Attention (GQA).
* Rotary Positional Embeddings (RoPE).
* SiLU activation function.
* Flash Attention for faster training.
* Multiphase pretraining procedure (warm-up, stable learning rate, annealing).
* Custom tokenizer to significantly reduce the number of parameters in the embedding layer.

TODOs:

* Ensure the model is deployable via vLLM
