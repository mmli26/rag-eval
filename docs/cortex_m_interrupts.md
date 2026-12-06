# Cortex-M exceptions and interrupts

## NVIC and priorities
The Nested Vectored Interrupt Controller (NVIC) on ARMv7-M cores such as the Cortex-M4 handles external interrupts. Each interrupt has a programmable priority, and a lower number means a higher priority. The STM32F4 implements 4 priority bits, stored in the upper nibble of each 8-bit priority field. An interrupt is enabled by setting its bit in an NVIC_ISER register, with 32 interrupts per register. Reset, NMI and HardFault have fixed negative priorities and always preempt configurable exceptions.

## Exception entry and return
On exception entry the core automatically pushes eight words onto the current stack: r0, r1, r2, r3, r12, lr, pc and xPSR. Because the hardware saves the caller-saved registers, interrupt handlers can be ordinary C functions. The link register is loaded with a special EXC_RETURN value such as 0xFFFFFFF9; bit 2 of EXC_RETURN tells whether the main stack (MSP) or the process stack (PSP) was used. Returning from the handler with that value unstacks the frame.

Tail-chaining lets the core go from one handler straight into another pending handler without unstacking and restacking, saving cycles. Late arrival lets a higher-priority interrupt that arrives during stacking take over the entry sequence.

## Faults
The configurable faults are MemManage, BusFault and UsageFault. If they are disabled in SCB->SHCSR, they escalate to HardFault. The Configurable Fault Status Register (CFSR) records the cause: for example the DIVBYZERO bit is set for an integer divide by zero when the DIV_0_TRP bit in the Configuration and Control Register is enabled, and UNDEFINSTR is set for an undefined instruction. A fault handler can read the stacked pc from the exception frame to find the faulting instruction.

## Sleep
The WFI (wait for interrupt) instruction puts the core to sleep until an interrupt arrives. A pending interrupt wakes WFI even when interrupts are masked with PRIMASK, which allows race-free check-then-sleep loops.
