# Cache memory

## Organization
A cache stores recently used blocks of memory close to the processor. An address is split into a tag, an index and a block offset. In a direct-mapped cache each block can live in exactly one line, chosen by the index bits. A set-associative cache lets a block occupy any of N ways within its set, and a fully associative cache lets it go anywhere. Higher associativity reduces conflict misses but needs more tag comparators and a replacement policy such as least recently used (LRU).

## The three Cs of misses
Compulsory misses happen on the first access to a block. Capacity misses happen because the working set is larger than the cache. Conflict misses happen when too many blocks map to the same set even though the cache has free space elsewhere.

## Write policies
A write-through cache updates memory on every store, usually through a write buffer. A write-back cache updates only the cache line and marks it dirty; memory is written when the dirty line is evicted, which saves bandwidth for repeated stores to the same line. On a write miss, write-allocate brings the line into the cache, while no-write-allocate sends the store straight to memory.

## Performance
Average memory access time (AMAT) equals hit time plus miss rate multiplied by miss penalty. For example, a 1 cycle hit time, a 5 percent miss rate and a 100 cycle miss penalty give an AMAT of 6 cycles. Multi-level caches reduce the effective miss penalty of the first level.
