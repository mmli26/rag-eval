# Pipeline hazards

## Data hazards and forwarding
A classic five stage pipeline has fetch, decode, execute, memory and writeback stages. A data hazard occurs when an instruction needs a result that an earlier instruction has not yet written back. Forwarding solves most data hazards by routing results from the execute or memory stage directly to the inputs of the execute stage.

A load-use hazard cannot be fully solved by forwarding because the loaded data is only available after the memory stage. The hazard detection unit must stall the pipeline for one cycle and insert a bubble. Compilers reduce these stalls by scheduling an independent instruction between the load and its first use.

## Structural hazards
A structural hazard happens when two instructions need the same hardware resource in the same cycle, for example a single memory port shared by instruction fetch and data access. Separate instruction and data caches, as in a Harvard-style memory system, remove this conflict.

## Control hazards and branch prediction
Control hazards come from branches: the processor either stalls, predicts, or flushes wrong-path instructions once the branch outcome is known. A branch predictor reduces the penalty by guessing the branch direction at fetch time. A static predictor might assume backward branches are taken, because they usually close loops. A dynamic two-bit saturating counter predictor changes its prediction only after two consecutive mispredictions, so a loop branch is mispredicted once per loop exit instead of twice. A branch target buffer caches the target address of taken branches so fetch can redirect without waiting for decode.
