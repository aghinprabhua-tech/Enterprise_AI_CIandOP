## 1. Transformer Attention Mechanics
Transformers use self-attention to understand relationships between words in a text sequence. Query, Key, and Value vectors help the model determine which words are important to each other. DistilBERT uses Transformer encoder layers to understand context and classify support tickets.

## 2. Token Limits
Text is divided into tokens before processing. Transformer models have a maximum input sequence length. If a document exceeds this limit, excess tokens may be truncated, causing loss of important context and reducing prediction accuracy.

## 3. Hallucination Trade-offs
Transformer models may produce incorrect predictions or misleading information. DistilBERT performs classification rather than free-form text generation, but its predictions can still be wrong. Confidence scores do not guarantee correctness. Validation, testing, and human review help reduce these risks.

## Conclusion
Transformer models provide efficient contextual understanding for NLP tasks. Their limitations in token capacity, prediction accuracy, and reliability must be considered when designing enterprise AI systems.
