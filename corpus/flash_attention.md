# Flash Attention

Flash Attention is an IO-aware exact attention algorithm for Transformer models.
Standard self-attention materializes the full N-by-N attention matrix in high
bandwidth memory, which makes it memory-bound and slow for long sequences.

Flash Attention avoids writing the large intermediate attention matrix to GPU
global memory. Instead it tiles the query, key, and value matrices into blocks
that fit in fast on-chip SRAM, and uses an online softmax to combine partial
results block by block. This reduces the number of memory reads and writes and
gives a large wall-clock speedup while producing numerically exact results.

Because it never stores the full attention matrix, Flash Attention also lowers
the memory footprint from quadratic to linear in sequence length, which lets
models train and run with much longer context windows on the same hardware.
