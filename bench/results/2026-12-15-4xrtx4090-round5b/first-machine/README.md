# The first machine, abandoned before any formal run

Vast instance 65914148: four RTX 4090s (driver 595.91.07) with an Intel Xeon
Platinum 8352V at 2.1 GHz, a quota of 69 cores. Its step model gave B* = 330,
validated on seed 114 (p99 TPOT 44.7 ms at 128), and `predictions/` was
committed from it in 8a14597.

The first formal run, seed21-x1.2-round_robin-seq-poll50, stopped after
about 30 s: a `GetWorkerState` poll took longer than the router's 1 s
deadline, and the router treats a failed poll as fatal (`round5.log`). A
second attempt of the same run, with `diagnosis/probe.py` polling every
worker every 100 ms beside the router, failed the same way. The probe
saw answers of 200 ms to 1.27 s from worker-1 while it held 140-190 decoding
requests, and `top` showed each worker process at 100-160% CPU. The handler
only copies the worker's state, so the time goes to waiting for the Python
interpreter in a busy worker. Round 5's 600 s windows kept the load for 11
to 19 s and never hit it on a faster CPU.

The code was left as it was. The machine was destroyed and the round moved
to one with an AMD CPU of the kind round 5 used; the step model, B* and
predictions in the parent directory are that machine's.
