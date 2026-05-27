# src/econguard/contracts/guard.py
"""
@requires_contract — enforcement decorator for EconGuard estimator functions.

Ensures that any estimator function is only called within an active AuditLedger
context that has recorded a validated contract. Uses threading.local() so that
the enforcement is thread-safe without global shared state.

Usage
-----
>>> from econguard.contracts.guard import requires_contract, activate_contract
>>>
>>> @requires_contract
... def run_twfe(data: pl.DataFrame) -> float:
...     ...
>>>
>>> # Without an active contract, raises ContractViolationError:
>>> run_twfe(data)  # raises ContractViolationError
>>>
>>> # Within an activate_contract context, works normally:
>>> with activate_contract(my_contract):
...     result = run_twfe(data)  # OK
"""
from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar, cast

from econguard.exceptions import ContractViolationError

if TYPE_CHECKING:
    from econguard.contracts.base import IdentificationContract

F = TypeVar("F", bound=Callable[..., Any])

# Thread-local storage for the active contract stack
_local: threading.local = threading.local()


def _get_stack() -> list[Any]:
    """Return the current thread's contract stack (creates it if missing)."""
    if not hasattr(_local, "contract_stack"):
        _local.__dict__["contract_stack"] = []
    return cast(list[Any], _local.__dict__["contract_stack"])


def _set_active_contract(contract: IdentificationContract | None) -> None:
    """
    Push or pop the active contract for the current thread.

    Called by AuditLedger to integrate the guard with the ledger context manager.

    Parameters
    ----------
    contract
        Pass an IdentificationContract to push it onto the stack (activate).
        Pass None to pop the innermost contract (deactivate).
    """
    stack = _get_stack()
    if contract is not None:
        stack.append(contract)
    elif stack:
        stack.pop()


def _get_active_contract() -> IdentificationContract | None:
    """Private alias for get_active_contract() (used by AuditLedger)."""
    return get_active_contract()


def get_active_contract() -> IdentificationContract | None:
    """
    Return the innermost active contract for the current thread, or None.

    Returns
    -------
    IdentificationContract | None
        The contract at the top of the thread-local stack, or None if the stack
        is empty (no active contract context).
    """
    stack = _get_stack()
    return stack[-1] if stack else None


@contextmanager
def activate_contract(
    contract: IdentificationContract,
) -> Generator[IdentificationContract, None, None]:
    """
    Context manager that makes *contract* the active contract for this thread.

    Contracts can be nested; the innermost contract is active.

    Parameters
    ----------
    contract
        The IdentificationContract to activate.

    Yields
    ------
    IdentificationContract
        The same contract passed in.
    """
    stack = _get_stack()
    stack.append(contract)
    try:
        yield contract
    finally:
        stack.pop()


def requires_contract(fn: F) -> F:
    """
    Decorator that enforces an active contract before calling *fn*.

    Raises
    ------
    ContractViolationError
        If called without an active contract in the current thread.

    Examples
    --------
    >>> @requires_contract
    ... def fit_model(data):
    ...     ...
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        contract = get_active_contract()
        if contract is None:
            raise ContractViolationError(
                f"{fn.__qualname__}() requires an active identification contract. "
                "Wrap the call in `with activate_contract(contract):` or inside an "
                "AuditLedger context that has logged a validated contract."
            )
        return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
