# Linker scripts and startup code

## Memory regions
A GNU ld linker script declares memory regions with the MEMORY command, for example FLASH at 0x08000000 and RAM at 0x20000000 on an STM32F4, and assigns output sections to them. Each section has a virtual memory address (VMA), where it lives at run time, and a load memory address (LMA), where its initial contents are stored in the image. For the .data section the VMA is in RAM but the LMA is in flash, written as `> RAM AT > FLASH`.

## Startup sequence
On a Cortex-M the first word of the vector table is the initial stack pointer and the second is the address of the reset handler. The reset handler copies the .data section from its load address in flash to RAM, fills the .bss section with zeros, and then calls main. Until this is done, global variables do not have their expected values. The vector table section is marked KEEP so that garbage collection with --gc-sections does not discard it, because nothing in the code references it directly.

## Arm Compiler and scatter files
The Keil MDK toolchain, armlink, describes the same layout with a scatter file. Load regions and execution regions replace MEMORY and SECTIONS, and the selector `*(RESET, +First)` places the vector table first. Instead of a hand-written copy loop, the C library entry point __main performs scatter-loading, copying RW data and zeroing ZI data before calling main. The initial stack pointer comes from the linker-defined symbol Image$$ARM_LIB_STACK$$ZI$$Limit when an ARM_LIB_STACK region is defined.
