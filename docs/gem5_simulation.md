# gem5 architectural simulation

## CPU models
gem5 offers several CPU models that trade speed for detail. AtomicSimpleCPU executes each instruction in one step with atomic memory accesses and is used for fast-forwarding. TimingSimpleCPU is also in-order and single-issue but models memory access timing through the memory system. MinorCPU is a detailed in-order pipelined model, and O3CPU is a detailed out-of-order model with a reorder buffer, rename and issue queues.

## Simulation modes
In syscall emulation (SE) mode gem5 runs a single user-space binary and emulates its system calls, so no kernel or disk image is needed. Full-system (FS) mode boots a real operating system kernel with devices, which is slower to set up but captures OS effects.

## Configuration and statistics
Simulations are configured with Python scripts that instantiate SimObjects such as CPUs, caches and memory controllers and connect their ports. After a run, gem5 writes statistics to m5out/stats.txt, including simulated ticks, committed instructions, IPC and cache miss rates. Custom accelerators can be attached as SimObjects on the memory bus and driven through memory-mapped registers.
