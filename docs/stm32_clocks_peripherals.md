# STM32F4 clocks and peripherals

## Clock sources and PLL
After reset the STM32F405 runs from the internal 16 MHz HSI RC oscillator. For accurate timing and full speed, firmware starts the external HSE crystal oscillator and feeds it into the main PLL. The PLL output is f_VCO / P, where f_VCO = f_input / M * N. With an 8 MHz crystal, M = 8, N = 336 and P = 2 give a 168 MHz system clock, and Q = 7 gives the 48 MHz clock required by USB.

Before switching SYSCLK to 168 MHz, the flash interface must be configured with 5 wait states at 3.3 V, otherwise instruction fetches fail. The APB1 bus is limited to 42 MHz and APB2 to 84 MHz, so the prescalers are set to divide by 4 and by 2. Timers on an APB bus whose prescaler is not 1 run at twice the bus clock, so the APB1 timers such as TIM2 are clocked at 84 MHz.

## Peripheral clock gating
Every peripheral clock is disabled after reset to save power. Firmware must set the matching enable bit in the RCC AHB1ENR, APB1ENR or APB2ENR register before touching a peripheral; register writes to an unclocked peripheral are ignored. USART1 is on APB2, TIM2 is on APB1 and the GPIO ports are on AHB1.

## USART baud rate
With 16x oversampling the USART baud rate equals f_PCLK divided by USARTDIV, and USARTDIV is stored in the BRR register as a fixed-point number with a 4-bit fraction. At an 84 MHz APB2 clock, 115200 baud needs a BRR value of about 729, or 0x2D9. Pins PA9 and PA10 must be switched to alternate function 7 to connect them to USART1.

## Timers
A general-purpose timer counts at the timer clock divided by PSC + 1 and generates an update event when the counter reaches the auto-reload value ARR. The update interrupt rate is therefore f_timer / ((PSC + 1) * (ARR + 1)). TIM2 and TIM5 have 32-bit counters, while the prescaler is always 16 bits.
