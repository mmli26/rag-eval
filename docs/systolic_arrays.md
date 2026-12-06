# Systolic arrays

## Structure
A systolic array is a grid of simple processing elements that pass data to their neighbors every clock cycle. In a matrix multiply accelerator each processing element holds a multiply-accumulate unit. Operands from the two input matrices flow across rows and down columns, and partial sums accumulate in place. Because each operand is fetched from memory once and then reused by every processing element it passes through, a systolic array achieves high arithmetic intensity.

## Dataflows
In a weight-stationary dataflow each processing element keeps one weight in a local register while activations stream past, which suits neural network inference where weights are reused across many inputs. In an output-stationary dataflow each processing element keeps its partial sum and both operands move. The Google TPU v1 used a 256 by 256 weight-stationary array of 8-bit multiply-accumulate units.

## Scaling limits
Larger arrays raise peak throughput but need more memory bandwidth to stay fed. When the array is too large for the available memory parallelism, the design becomes memory-bound and adding more processing elements gives no further speedup. The roofline model captures this: attainable throughput is the minimum of peak compute and memory bandwidth times arithmetic intensity. Design-space exploration sweeps array size, matrix size and memory parameters to find this knee. Small matrices also underutilize a large array, because filling and draining the pipeline takes a number of cycles proportional to the array dimension.
