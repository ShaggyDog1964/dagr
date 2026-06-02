# src/econguard/contracts/guard.py
"""
@requires_contract — enforcement decorator for EconGuard estimator functions.

Ensures that any estimator function is only called within an active AuditLedger
context that has recorded a validated contract. Uses contextvars.ContextVar so
that the enforcement is isolated per asyncio task AND per thread — correct in:
  - Synchronous Python code (each call stack)
  - FastAPI async handlers (each concurrent request has its own task context)
  - Multi-threaded servers (each thread has its own context)

threading.local() would be broken in async FastAPI because concurrent requests
can share the same OS thread, causing contract context to leak between requests.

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
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar, cast

from econguard.exceptions import ContractViolationError

if TYPE_CHECKING:
    from econguard.contracts.base import IdentificationContract

F = TypeVar("F", bound=Callable[..., Any])

# ContextVar holding an immutable tuple (the contract stack).
# Using a tuple ensures no shared mutable state between asyncio tasks —
# each task inherits a copy of the context, and we always replace (never mutate).
_contract_stack: ContextVar[tuple[Any, ...]] = ContextVar(
    "_contract_stack", default=()
)


def _set_active_contract(contract: IdentificationContract | None) -> None:
    """
    Push or pop the active contract for the current asyncio task / thread.

    Called by AuditLedger to integrate the guard with the ledger context manager.

    Parameters
    ----------
    contract
        Pass an IdentificationContract to push it onto the stack (activate).
        Pass None to pop the innermost contract (deactivate).
    """
    stack = _contract_stack.get()
    if contract is not None:
        _contract_stack.set(stack + (contract,))
    else:
        _contract_stack.set(stack[:-1] if stack else ())


def _get_active_contract() -> IdentificationContract | None:
    """Private alias for get_active_contract() (used by AuditLedger)."""
    return get_active_contract()


def get_active_contract() -> IdentificationContract | None:
    """
    Return the innermost active contract for the current task/thread, or None.

    Returns
    -------
    IdentificationContract | None
        The contract at the top of the context stack, or None if empty.
    """
    stack = _contract_stack.get()
    return cast("IdentificationContract | None", stack[-1] if stack else None)


@contextmanager
def activate_contract(
    contract: IdentificationContract,
) -> Generator[IdentificationContract, None, None]:
    """
    Context manager that makes *contract* the active contract for this task/thread.

    Contracts can be nested; the innermost contract is active.
    Uses ContextVar token reset for correct async isolation.

    Parameters
    ----------
    contract
        The IdentificationContract to activate.

    Yields
    ------
    IdentificationContract
        The same contract passed in.
    """
    stack = _contract_stack.get()
    token = _contract_stack.set(stack + (contract,))
    try:
        yield contract
    finally:
        _contract_stack.reset(token)


def requires_contract(fn: F) -> F:
    """
    Decorator that enforces an active contract before calling *fn*.

    Raises
    ------
    ContractViolationError
        If called without an active contract in the current task/thread.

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
