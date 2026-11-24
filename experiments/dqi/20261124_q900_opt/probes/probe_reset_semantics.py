import kickmix as km
import numpy as np

def read_after(src, qid, nshots=8):
    c = km.Circuit(src)
    sim = km.Simulator(batch_size=nshots, seed=12345)
    sim.do(c)
    return sim.read_within_shot(km.q(qid), shot_index=0), [sim.read_within_shot(km.q(qid), shot_index=i) for i in range(nshots)]

# does X then HMR reset the qubit to |0>?
for src, label in [
    ("X q0\nX q1", "X q0 (control: no HMR)"),
    ("X q1\nHMR q1 b0", "X then HMR -> is q1 |0>?"),
    ("X q1\nR q1", "X then R -> is q1 |0>?"),
    ("HMR q1 b0", "HMR on |0>"),
    ("X q1\nX q2\nCX q1 q2\nHMR q1 b0", "entangle then HMR q1"),
]:
    c = km.Circuit(src)
    sim = km.Simulator(batch_size=8, seed=1)
    sim.do(c)
    vals = [sim.read_within_shot(km.q(1), shot_index=i) for i in range(8)]
    print(f"{label:40s} q1={vals}")

# check classical bit content after HMR of X|0>
c = km.Circuit("X q1\nHMR q1 b0")
sim = km.Simulator(batch_size=4, seed=7)
sim.do(c)
print("b0 after HMR of |1> :", [sim.read_within_shot(km.b(0), shot_index=i) for i in range(4)])
c = km.Circuit("HMR q1 b0")
sim = km.Simulator(batch_size=4, seed=7)
sim.do(c)
print("b0 after HMR of |0> :", [sim.read_within_shot(km.b(0), shot_index=i) for i in range(4)])

# Z-basis measure? test HMR basis by measuring |+> (H|0>)
c = km.Circuit("H q1\nHMR q1 b0")
sim = km.Simulator(batch_size=16, seed=7)
sim.do(c)
print("b0 after H then HMR (X-basis measure -> should be ~all 0 if HMR measures Z after H):",
      [sim.read_within_shot(km.b(0), shot_index=i) for i in range(16)])
