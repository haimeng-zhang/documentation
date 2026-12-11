# Divide-and-Conquer Parity for Feedforward Corrections

A reference for adding the divide-and-conquer (D&C) parity optimization to the
IBM Quantum tutorial *Long-range entanglement with dynamic circuits*
(`https://quantum.cloud.ibm.com/docs/en/tutorials/long-range-entanglement`).

---

## 1. The problem

The long-range CNOT (LRCX) protocol ends with a **feedforward correction**
step. After the mid-circuit Bell-basis measurements:

- An **X** gate must be applied to the **target** qubit iff the parity of all
  ZZ measurement outcomes (register `c1`, `k = n // 2` bits) is odd.
- A **Z** gate must be applied to the **control** qubit iff the parity of all
  XX measurement outcomes (register `c2`, `k + x0 - 1` bits) is odd.

The tutorial computes each parity as a chained classical expression:

```python
parity_ZZ = expr.lift(c1[0])
for i in range(1, k):
    parity_ZZ = expr.bit_xor(c1[i], parity_ZZ)   # c1[k-1] ^ ... ^ c1[1] ^ c1[0]
```

This gives constant *quantum* depth (one conditional X, one conditional Z),
but the classical expression is a **serial chain of `m − 1` one-bit XORs**
(`m` = number of measurement bits). The control electronics evaluate this
chain in real time while the qubits idle and decohere, so the **feedforward
latency scales as O(m) = O(distance / 2)**. The tutorial itself identifies
this classical latency as the reason dynamic circuits underperform the
unitary baseline at short distances.

---

## 2. The strategy hierarchy

| Strategy | Sequential classical ops | Idea |
|---|---|---|
| Naive | `m` | XOR the `m` bits one at a time |
| Split correction | `m / 2` | Sweep corrections from the middle outward so each correction needs only half the bits (**GHZ-prep only — does not apply to LRCX**, where each correction genuinely depends on *all* outcomes) |
| **Divide-and-conquer** | `log2(m)` | Treat the register as a machine **word**; fold it with word-wide XOR + shift operations |

Only D&C transfers to the LRCX tutorial.

---

## 3. How the divide-and-conquer fold works

The controller's `bit_xor` and `shift_right` act on **all bits of a register
in a single operation**. Exploit this by repeatedly XOR-ing the top half of
the active bits onto the bottom half:

```text
w ^= w >> 8     # 16 active bits -> 8   (one controller op)
w ^= w >> 4     #  8 active bits -> 4
w ^= w >> 2     #  4 active bits -> 2
w ^= w >> 1     #  2 active bits -> 1
# bit 0 of w now holds the parity of all original bits
```

Key details:

- **Zero padding.** If `m` is not a power of two, conceptually pad up to the
  next power of two — zeros do not change parity. `shift_right` on a
  fixed-width `Uint` shifts zeros in from the top, so this happens
  automatically. First shift = half the next power of two:
  `1 << ((m - 1).bit_length() - 1)`.
- **`qc.store` makes the fold real-time and stateful.** Each fold reads its
  own previous result (`w ^= w >> s` is a read-modify-write), so intermediates
  must be materialized. `QuantumCircuit.store(location, expression)` is the
  dynamic-circuits primitive that writes a classical expression's value into
  a classical register/variable *during execution*, between quantum
  operations. One `store` per fold = one sequential controller op.
- **Scratch register preserves raw data.** Fold into a fresh scratch register
  rather than in place, so the raw measurement outcomes survive in the
  results (useful for debugging/postselection). The tutorial's analysis only
  reads `data.cr` by name, so extra registers are harmless.
- **Final condition.** `expr.index(scratch, 0)` extracts bit 0 as the
  `if_test` condition.

Example payoff at distance 60: `k = 30` ZZ bits → pad to 32 → shifts of
16, 8, 4, 2, 1 → **5 `store` ops instead of 29 chained XORs**.

---

## 4. Code implementation

### 4.1 Helper: unique register names

```python
def unique_creg_name(qc, prefix):
    """Get a register name not already used in this circuit."""
    existing = {reg.name for reg in qc.cregs}
    suffix = 0
    while (name := f"{prefix}_{suffix}") in existing:
        suffix += 1
    return name
```

### 4.2 Modified `apply_ffwd_corrections`

```python
def apply_ffwd_corrections(qc, divide_and_conquer=False):
    control = 0
    target = qc.num_qubits - 1
    n = qc.num_qubits - 2

    k = int(n / 2)
    x0 = check_even(n)

    # Unpack BEFORE any scratch registers are appended, so positional
    # unpacking stays valid.
    if n > 1:
        _, c1, c2 = qc.cregs
    elif n > 0:
        _, c2 = qc.cregs

    def parity_naive(reg, nbits):
        """Chain of 1-bit XORs: nbits - 1 sequential classical ops."""
        out = expr.lift(reg[0])
        for i in range(1, nbits):
            out = expr.bit_xor(reg[i], out)
        return out

    def parity_dnc(reg, nbits):
        """Word-wide XOR fold: ceil(log2(nbits)) sequential classical ops."""
        if nbits <= 4:
            # Fold overhead not worth it for tiny registers; also avoids
            # allocating a scratch register needlessly.
            return parity_naive(reg, nbits)

        scratch = ClassicalRegister(reg.size, unique_creg_name(qc, "scratch"))
        qc.add_register(scratch)

        # First fold reads from the measurement register...
        shift = 1 << ((nbits - 1).bit_length() - 1)  # half of next power of 2
        qc.store(scratch, expr.bit_xor(reg, expr.shift_right(reg, shift)))

        # ...then keep folding the scratch word in place.
        while (shift := shift // 2):
            qc.store(
                scratch,
                expr.bit_xor(scratch, expr.shift_right(scratch, shift)),
            )
        return expr.index(scratch, 0)

    parity = parity_dnc if divide_and_conquer else parity_naive

    if n > 1:
        parity_ZZ = parity(c1, k)           # all ZZ outcomes live in c1
    if n > 0:
        parity_XX = parity(c2, k + x0 - 1)  # all XX outcomes live in c2

    if n > 0:
        with qc.if_test(parity_XX):
            qc.z(control)
    if n > 1:
        with qc.if_test(parity_ZZ):
            qc.x(target)
    return qc
```

### 4.3 Pipeline plumbing

```python
def lrcx(distance, prep_barrier=True, pre_measure_barrier=True,
         divide_and_conquer=False):
    qc = initialize_circuit(distance)
    qc = prepare_bell_pairs(qc, prep_barrier)
    qc = measure_bell_basis(qc, pre_measure_barrier)
    qc = apply_ffwd_corrections(qc, divide_and_conquer=divide_and_conquer)
    return qc
```

### 4.4 Circuit generation (third circuit family)

```python
circuits_dnc = []
for distance in distances:
    for basis in basis_list:
        circuits_dnc.append(
            measure_in_basis(
                lrcx(distance, prep_barrier=False, divide_and_conquer=True),
                basis=basis,
            )
        )
```

Downstream steps mirror the existing dynamic-circuit blocks:

- **Transpile** with the same `chosen_layouts[qc.num_qubits - 2]` initial
  layouts as the other families (apples-to-apples on the same physical chain).
- **Run** a third `jobs_dnc` list inside the same `Batch`, interleaved per
  trial with the other two families, so all variants share the same
  calibration snapshot and device drift is washed out.
- **Post-process** with an exact copy of the fidelity loop — it accesses
  `result[...].data.cr.get_counts()` by register *name*, so scratch
  registers are ignored automatically.
- **Plot** a third `errorbar` curve, e.g. "Dynamic (divide-and-conquer)".

---

## 5. Design decisions (rationale)

| Decision | Why |
|---|---|
| Flag (`divide_and_conquer=False`) instead of replacing the naive version | Naive version carries the pedagogy (readable statement of "condition on the parity of all outcomes"); flag turns the optimization into a measurable A/B experiment; escape hatch if a backend rejects `store`. Default `False` is byte-identical to the published tutorial, preserving reproducibility. |
| `nbits <= 4` bail-out to naive | For 2–4 bits the chain is 1–3 XORs vs. 1–2 stores *plus* a scratch register — no win; keeps small-distance circuits free of `store` instructions; handles `n == 1` (single bit → `expr.lift`). |
| Scratch register, not in-place fold | Preserves raw measurement outcomes in results; costs nothing. |
| Scratch registers appended *after* `_, c1, c2 = qc.cregs` | Positional unpacking assumes the original register order; appending never disturbs `qc.cregs[0]`, so `measure_in_basis`'s `cr = qc.cregs[0]` still works. |
| Variable-width registers (k bits, not 32) are fine | The fold does not require 32-bit registers — only that all relevant bits live in **one** register (already true: ZZ in `c1`, XX in `c2`), and that `shift_right` zero-fills (it does). |

---

## 6. Verification checklist

- [ ] With `divide_and_conquer=False`, generated circuits are identical to
      the original tutorial's (regression check).
- [ ] With the flag on, distances 0–3 produce circuits **identical** to the
      naive ones (the `nbits <= 4` bail-out) — fidelities at those distances
      should match within statistics; a built-in sanity check.
- [ ] Noiseless `AerSimulator` run: fidelity = 1.0 for the D&C circuits at
      all distances (correctness of the fold).
- [ ] Count `store` instructions at the largest distance: expect
      `ceil(log2(next_pow2(k)))` per parity (e.g., 5 folds for k = 30),
      vs. 0 in the naive version.
- [ ] **Smoke-test transpilation + one hardware job on a single
      largest-distance D&C circuit before queueing full trials.** `store`
      and register-wide shift expressions travel a newer path through the
      transpiler/runtime than plain `if_test` chains; support may vary by
      backend (the tutorial already hand-patches `IfElseOp` into the target,
      a hint that this territory is early-access).
- [ ] All three families transpiled with the same initial layouts and run
      interleaved in one `Batch`.
- [ ] Fidelity post-processing unchanged and working on `jobs_dnc`
      (register-name access ignores scratch registers).

## 7. Expected results and interpretation

- Any fidelity separation between the two dynamic curves should appear only
  at **large distances**, where the parity chain is long; curves must
  coincide at distances 0–3 by construction.
- Best case: the D&C curve lifts fidelity at large separation and shifts the
  dynamic/unitary **crossover point** to shorter distances.
- Null result is also informative: the actual latency saving is
  `(m − log2 m) × τ` where τ (per-op controller latency) is not public; if
  readout time (~2.3 µs on Heron r2) dominates τ·m, the win may be invisible
  — in which case consider featuring the flag less prominently.
- D&C does **not** change measurement count or two-qubit depth — those are
  already constant/optimal in the dynamic protocol. It only shrinks the
  classical feedforward window.

---

*Origin: the fold is the classic software parity bit-trick
(`x ^= x >> 16; x ^= x >> 8; ...`) executed on quantum control hardware via
Qiskit's real-time classical expressions (credit for the Qiskit
implementation idea: Jake Lishman). Reference protocol: E. Bäumer et al.,
"Efficient Long-Range Entanglement using Dynamic Circuits,"
arXiv:2308.13065.*
