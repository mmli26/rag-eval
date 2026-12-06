# RISC-V ISA notes

## Base integer ISA
RV32I has 32 general-purpose registers, x0 to x31, each 32 bits wide. Register x0 is hardwired to zero: writes to it are discarded, which lets instructions such as `addi x0, x0, 0` act as a NOP. The standard calling convention gives the registers ABI names: x1 is the return address `ra`, x2 is the stack pointer `sp`, a0 to a7 carry arguments and return values, s0 to s11 are callee-saved and t0 to t6 are temporaries.

Instructions are 32 bits long and come in six formats: R-type for register-register operations, I-type for immediates and loads, S-type for stores, B-type for conditional branches, U-type for upper immediates (LUI, AUIPC) and J-type for JAL. The source and destination register fields sit in the same bit positions in every format, which keeps the decoder simple.

## M extension: multiply and divide
The M extension adds integer multiplication and division. MUL writes the lower 32 bits of the product of two registers. MULH writes the upper 32 bits of the signed by signed product, while MULHU does the same for unsigned operands and MULHSU for a signed by unsigned pair. To compute a full 64-bit product, issue MULH followed by MUL with the same source registers so the hardware can fuse them.

DIV performs signed integer division and DIVU performs unsigned division; REM and REMU return the remainder. Division by zero does not trap in RISC-V: the quotient is all ones and the remainder equals the dividend. Signed overflow, dividing the most negative number by minus one, returns the dividend as the quotient and zero as the remainder. Because no exception is raised, software that needs a trap must test the divisor explicitly.
