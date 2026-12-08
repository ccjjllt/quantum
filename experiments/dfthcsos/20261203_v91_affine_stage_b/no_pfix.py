"""Compile a V91 Stage B plan against all physical word bits with no bank correction gate."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import time


@lru_cache(maxsize=1)
def _compiler():
    # The Kaggle worker stages these two files together. In a checkout the
    # compiler is in the earlier breakthrough experiment.
    here = Path(__file__).resolve().parent
    path = here / "h8_standalone_brot.py"
    if not path.is_file():
        path = here.parent / "20261201_breakthrough" / path.name
    spec = importlib.util.spec_from_file_location("h8_standalone_brot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_zero_pfix(words_all, slot_k, plan, *, max_toffolis=None,
                    mu_trials=12, seed=0, bank_mu=None, deadline=None):
    """Return (ir, kmx_text, stats) for this exact word table, or raise.

    bank_mu selects an explicit tail-one annihilator first. Remaining probes
    select admissible bank hyperplanes in reproducible order. mu_trials bounds
    their total number, and deadline is an optional absolute monotonic time.
    The optional cap applies to emitted physical CCX gates. A returned circuit
    has passed slot-local forward, reverse, cleanup and per-outcome phase checks.
    Integrated family acceptance and dead-word eligibility use evidence.py.
    """
    if not __debug__:
        raise RuntimeError("the physical emitter requires Python assertions")
    import numpy as np

    words = np.asarray(words_all)
    if words.shape != (1219, 75) or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("expected a 1219 by 75 integer V91 angle-word table")
    if np.any(words < 0) or np.any(words > 127):
        raise ValueError("angle words must fit seven bits")
    if not isinstance(slot_k, int) or not 0 <= slot_k < 15:
        raise ValueError("invalid V91 loader slot")
    if max_toffolis is not None and (type(max_toffolis) is not int or max_toffolis < 0):
        raise ValueError("max_toffolis must be a nonnegative integer")

    if type(mu_trials) is not int or mu_trials < 1:
        raise ValueError("mu_trials must be a positive integer")
    compiler = _compiler()
    failures = []
    compiled = None
    for attempt in range(mu_trials):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"Stage C deadline after {attempt} bank probes")
        explicit = bank_mu if attempt == 0 else None
        trial_index = max(0, attempt - int(bank_mu is not None))
        try:
            compiled = compiler.build_ir_and_emit(
                words, slot_k, plan, nsel=11, use_hyperplane_bank=True,
                batch_size=5, brot=7, include_pfix=False, bank_mu=explicit,
                bank_mu_trial=trial_index, bank_mu_seed=seed,
            )
            break
        except compiler.NoMoreBankHyperplanes:
            break
        except (compiler.BankHyperplaneRejected, compiler.SingularReadout, compiler.UnexpressibleWire) as exc:
            failures.append(str(exc))
    if compiled is None:
        last = failures[-1] if failures else "no available bank dictionary"
        raise ValueError(f"no zero-pfix physical readout after {len(failures)} trials: {last}")
    ir, kmx, stats = compiled
    features = ir["features"]
    if any(f["name"] == "pfix" for f in features):
        raise ValueError("unexpected bank correction product")
    if sum(f["kind"] == "product" for f in features) != len(plan["prods"]):
        raise ValueError("emitted product count differs from Stage B plan")
    ccx = sum(line.startswith("CCX ") for line in kmx.splitlines())
    if ccx != stats["toffolis"] or ccx != len(features):
        raise ValueError("physical CCX count differs from the compiled features")
    if stats["qubits"] > 128:
        raise ValueError(f"emitted circuit needs {stats['qubits']} qubits")
    if max_toffolis is not None and ccx > max_toffolis:
        raise ValueError(f"emitted {ccx} CCX exceeds the requested limit {max_toffolis}")
    return ir, kmx, {**stats, "pfix": 0, "verified_slot_addresses": len(words),
                     "bank_mu": ir["meta"]["bank_mu"], "mu_attempts": attempt + 1}
