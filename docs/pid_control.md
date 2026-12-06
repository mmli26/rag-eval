# PID control

## The three terms
A PID controller computes its output from the error e between the setpoint and the measured value. The proportional term Kp * e reacts to the present error. The integral term Ki times the accumulated error removes steady-state error, because it keeps growing until the error is zero. The derivative term Kd times the rate of change of the error adds damping and reduces overshoot, but it amplifies high-frequency measurement noise, so it is usually low-pass filtered.

## Practical issues
Integral windup happens when the actuator saturates, for example a motor driver at full duty cycle, while the integral keeps accumulating error. When the error finally changes sign, the oversized integral causes a large overshoot. Anti-windup schemes clamp the integrator or stop integrating while the output is saturated. Computing the derivative on the measurement instead of the error avoids a derivative kick when the setpoint changes in a step.

## Discrete implementation and tuning
On a microcontroller the controller runs at a fixed sample period T, often from a timer interrupt. The integral becomes a running sum of e * T and the derivative becomes the difference between successive samples divided by T. A fixed sample rate matters because the gains are only valid for the period they were tuned at. The Ziegler-Nichols method raises the proportional gain until the loop oscillates steadily at the ultimate gain Ku with period Tu, then derives Kp, Ki and Kd from those two values.
