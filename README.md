# Comparison of hyperparameters that affect the decoder only transformer  🚀

A decoder-only Transformer language model implemented and comapared using PyTorch and trained on the TinyStories dataset.

The goal of this project is to understand how decoder-only models work internally by implementing:

- Tokenization
- Dataset creation
- Input-target generation
- Transformer architecture
- Self Attention
- Causal masking
- Training loop
- Text generation


## Project Pipeline


```
TinyStories Dataset

        ↓

Tokenizer

        ↓

Token IDs

        ↓

Input / Target Creation

        ↓

decoder_only Transformer

        ↓

Training

        ↓

Text Generation
```


---

# Dataset Preparation

The model learns using next-token prediction.

Example:

Input:

```
[1,2,3]
```

Target:

```
[2,3,4]
```

The model learns:

```
Given previous tokens → predict next token
```


---

# **Experiments**

I experimented with:

1. Context Length
2. Embedding Dimension
3. Optimizer Comparison


All experiments were performed on the same dataset.


---

# 1. Context Length Comparison


Experiments were performed with:

- context_length = 64
- context_length = 128
- context_length = 512


## Training for Same Number of Epochs

## Graph of comparison is in images/context_length.png (for visual comaparison)

### Model_64

```
Epoch 0 Loss : 8.8648
Epoch 1 Loss : 8.5823
Epoch 2 Loss : 8.4567
Epoch 3 Loss : 8.3909
Epoch 4 Loss : 8.3524

Time taken:
1038 seconds
```


### Model_128

```
Epoch 0 Loss : 9.2313
Epoch 1 Loss : 9.0448
Epoch 2 Loss : 8.9071
Epoch 3 Loss : 8.7990
Epoch 4 Loss : 8.7117

Time taken:
464 seconds
```


### Model_512

```
Epoch 0 Loss : 9.3550
Epoch 1 Loss : 9.3317
Epoch 2 Loss : 9.3087
Epoch 3 Loss : 9.2862
Epoch 4 Loss : 9.2639

Time taken:
13 seconds
```


## Observation

From the above results:

```
Lowest loss:

model_64 < model_128 < model_512
```


The smaller context length performed better when training for the same number of epochs.


## Why?


The dataset is small.

Smaller context lengths create more training samples.

Example:

For context length = 64:

```
tokens:

1000 tokens


possible samples:

1000 - 64
≈ 936 samples
```


For context length = 512:

```
1000 - 512
≈ 488 samples
```


Therefore:

```
context_length ↓

training samples ↑

learning opportunities ↑

loss ↓
```


This is why model_64 learns faster on a small dataset.



---

# Training With Same Optimizer Steps


To make comparison fair, I trained all models for the same number of optimizer updates.
## Graph of comparison is in images/context_length_optimizer_step.png (for visual comaparison)

## Model_64

```
Step 1000/5000 Loss: 8.3819
Step 2000/5000 Loss: 8.3258
Step 3000/5000 Loss: 8.3182
Step 4000/5000 Loss: 8.2935
Step 5000/5000 Loss: 8.3551
```


## Model_128

```
Step 1000/5000 Loss: 8.6926
Step 2000/5000 Loss: 8.7233
Step 3000/5000 Loss: 8.7082
Step 4000/5000 Loss: 8.5796
Step 5000/5000 Loss: 8.6197
```


## Model_512

```
Step 1000/5000 Loss: 8.8272
Step 2000/5000 Loss: 8.7025
Step 3000/5000 Loss: 7.9083
Step 4000/5000 Loss: 8.0681
Step 5000/5000 Loss: 7.6927
```


## Observation

When optimizer steps are equal:

```
model_512 achieved the lowest final loss
```

because every model receives the same number of parameter updates.


A larger context provides:

- more previous tokens
- more information
- better sequence understanding


However, it requires more data to perform consistently.


---

# 2. Embedding Dimension Experiment


Used model_128 architecture.

Compared:

```
Embedding dimension:

64
128
256
```
## Graph of comparison is in images/emb_dim.png (for visual comaparison)

## Embedding Dimension = 64

(Same result as model_128 baseline)

```
Epoch 0 Loss : 9.2313
Epoch 4 Loss : 8.7117
```



## Embedding Dimension = 128

```
Epoch 0 Loss : 8.9050
Epoch 1 Loss : 8.5460
Epoch 2 Loss : 8.4343
Epoch 3 Loss : 8.3819
Epoch 4 Loss : 8.3524
```


## Embedding Dimension = 256

```
Epoch 0 Loss : 9.0459
Epoch 1 Loss : 8.6549
Epoch 2 Loss : 8.4917
Epoch 3 Loss : 8.4042
Epoch 4 Loss : 8.3507
```


## Observation


Increasing embedding dimension improves model capacity.


Higher embedding size allows the model to represent more complex patterns.

However:

```
embedding size ↑

parameters ↑

training cost ↑
```


For this dataset:

Embedding dimension 128 and 256 performed similarly.



---

# 3. Optimizer Comparison


Compared:

- SGD
- AdamW

## Graph of comparison is in images/optimizer.png (for visual comaparison)
## SGD

Used model_128 results:

```
Epoch 0 Loss : 9.2313
Epoch 4 Loss : 8.7117
```



## AdamW


```
Epoch 0 Loss : 5.1031

Epoch 1 Loss : 3.6018

Epoch 2 Loss : 3.0398

Epoch 3 Loss : 2.6571

Epoch 4 Loss : 2.3992


Time:
479 seconds
```


## Observation


AdamW significantly outperformed SGD.


Reason:

AdamW provides:

- adaptive learning rates
- better parameter updates
- weight decay regularization


For Transformer based models:

```
AdamW > SGD
```


---

# Training Graphs



## Context Length Comparison

![Context Length Results](images/context_length.png)



## Embedding Dimension Comparison

![Embedding Results](images/embedding.png)



## Optimizer Comparison

![Optimizer Results](images/optimizer.png)



---

# Future Improvements

- Add Multi-head Attention
- Add dropout
- Add learning rate scheduler
- Train on larger TinyStories dataset
- Improve tokenizer
- Add text generation sampling strategies


---

# Conclusion

This project helped understand how GPT models learn internally.

Main observations:

- Smaller context length performs better on limited data
- Larger context benefits when training steps/data increase
- Larger embeddings improve representation ability
- AdamW is much better suited for Transformer training


Built from scratch using PyTorch ❤️