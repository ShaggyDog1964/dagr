# src/econguard/validators/suite.py
"""
ValidationSuite — orchestrator that runs the full assumption battery for a contract.

Usage:
    suite = ValidationSuite(contract, data)
    result = suite.run(significance_level=0.05, verbose=True)

The suite selects validators based on the contract type (DiffInDiffContract or IVContract),
runs each validator, aggregates verdicts into a ValidationSuiteResult, and optionally
renders a rich terminal report.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from econguard.contracts.results import ValidationResult, ValidationSuiteResult
from econguard.types import SignificanceLevel, Verdict

if TYPE_CHECKING:
    from econguard.contracts.base import IdentificationContract
    from econguard.contracts.did import DiffInDiffContract
    from econguard.contracts.iv import IVContract


def _aggregate_verdict(results: list[ValidationResult]) -> Verdict:
    """
    Reduce a list of ValidationResult statuses to a single suite-level Verdict.

    Priority (worst wins):
        1. INVALID     — any hard failure → INVALID
        2. FRAGILE     — any fragile (not used by validators, reserved for Phase 3)
        3. VALID_CONDITIONAL — any marginal → VALID_CONDITIONAL
        4. VALID       — all passed
    """
    statuses = {r.status for r in results}
    if Verdict.INVALID in statuses:
        return Verdict.INVALID
    if Verdict.FRAGILE in statuses:
        return Verdict.FRAGILE
    if Verdict.VALID_CONDITIONAL in statuses:
        return Verdict.VALID_CONDITIONAL
    return Verdict.VALID


def _rich_report(suite_result: ValidationSuiteResult) -> None:
    """Render a rich terminal preflight report for the ValidationSuiteResult."""
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:
        _plain_report(suite_result)
        return

    console = Console()

    verdict_colour = {
        Verdict.VALID: "green",
        Verdict.VALID_CONDITIONAL: "yellow",
        Verdict.FRAGILE: "orange3",
        Verdict.INVALID: "red",
    }

    colour = verdict_colour.get(suite_result.verdict, "white")
    console.print(
        f"\n[bold {colour}]EconGuard Preflight — {suite_result.verdict.upper()}[/bold {colour}]",
        highlight=False,
    )
    console.print(
        f"  Contract : [dim]{suite_result.contract_id}[/dim]  "
        f"Strategy : [dim]{suite_result.strategy}[/dim]"
    )
    console.print(
        f"  Tested   : [dim]{suite_result.tested_at.strftime('%Y-%m-%d %H:%M:%S UTC')}[/dim]"
    )

    table = Table(
        show_header=True,
        header_style="bold",
        border_style="dim",
        expand=False,
    )
    table.add_column("Assumption", style="cyan", no_wrap=True)
    table.add_column("Status", justify="center")
    table.add_column("Statistic", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Interpretation", overflow="fold")

    for r in suite_result.results:
        colour = verdict_colour.get(r.status, "white")
        stat_str = f"{r.statistic:.3f}" if r.statistic is not None else "—"
        p_str = f"{r.p_value:.4f}" if r.p_value is not None else "—"
        table.add_row(
            str(r.assumption).split(".")[-1],
            f"[{colour}]{r.status.upper()}[/{colour}]",
            stat_str,
            p_str,
            r.interpretation,
        )

    console.print(table)
    pass_rate = f"{suite_result.pass_rate:.0%}"
    console.print(f"\n  Pass rate : {pass_rate}  ({len(suite_result.results)} tests)\n")


def _plain_report(suite_result: ValidationSuiteResult) -> None:
    """Fallback plain-text report when rich is unavailable."""
    print(f"\nEconGuard Preflight — {suite_result.verdict.upper()}")
    print(f"  Contract : {suite_result.contract_id}  Strategy : {suite_result.strategy}")
    for r in suite_result.results:
        p_str = f"p={r.p_value:.4f}" if r.p_value is not None else "p=n/a"
        print(f"  [{r.status.upper():18s}] {r.assumption!s:40s}  {p_str}")
    print()


class ValidationSuite:
    """
    Orchestrate the assumption validation battery for a causal identification contract.

    Parameters
    ----------
    contract : IdentificationContract subclass (DiffInDiffContract or IVContract)
    data     : polars DataFrame containing all required columns

    Example
    -------
    >>> from econguard import DiffInDiffContract
    >>> import polars as pl
    >>> contract = DiffInDiffContract(...)
    >>> suite = ValidationSuite(contract, data)
    >>> result = suite.run(significance_level=0.05, verbose=True)
    """

    def __init__(
        self,
        contract: IdentificationContract,
        data: pl.DataFrame | pl.LazyFrame,
    ) -> None:
        self.contract = contract
        self.data: pl.DataFrame = (
            data.collect() if isinstance(data, pl.LazyFrame) else data
        )

    def run(
        self,
        *,
        significance_level: SignificanceLevel = 0.05,
        fail_fast: bool = False,
        verbose: bool = True,
    ) -> ValidationSuiteResult:
        """
        Run the full assumption battery and return a ValidationSuiteResult.

        Parameters
        ----------
        significance_level : α-level for all hypothesis tests (default 0.05)
        fail_fast          : stop after first INVALID result (default False)
        verbose            : print a rich terminal report (default True)
        """
        from econguard.contracts.did import DiffInDiffContract
        from econguard.contracts.iv import IVContract

        results: list[ValidationResult] = []

        if isinstance(self.contract, DiffInDiffContract):
            results = self._run_did(
                self.contract,
                significance_level=significance_level,
                fail_fast=fail_fast,
            )
        elif isinstance(self.contract, IVContract):
            results = self._run_iv(
                self.contract,
                significance_level=significance_level,
                fail_fast=fail_fast,
            )
        else:
            raise TypeError(
                f"Unsupported contract type: {type(self.contract).__name__}. "
                "Expected DiffInDiffContract or IVContract."
            )

        verdict = _aggregate_verdict(results)
        suite_result = ValidationSuiteResult(
            contract_id=self.contract.contract_id,
            strategy=str(self.contract.strategy),
            results=results,
            verdict=verdict,
        )

        if verbose:
            _rich_report(suite_result)

        return suite_result

    # ── Private dispatch methods ──────────────────────────────────────────────

    def _run_did(
        self,
        contract: DiffInDiffContract,
        *,
        significance_level: SignificanceLevel,
        fail_fast: bool,
    ) -> list[ValidationResult]:
        from econguard.validators.did import (
            AnticipationValidator,
            AttritionValidator,
            ParallelTrendsValidator,
            SpilloverValidator,
        )

        validators: list[Any] = [
            ParallelTrendsValidator(),
            AnticipationValidator(),
            AttritionValidator(),
            SpilloverValidator(),
        ]

        results: list[ValidationResult] = []
        for v in validators:
            r = v.run(self.data, significance_level=significance_level, contract=contract)
            results.append(r)
            if fail_fast and r.status == Verdict.INVALID:
                break
        return results

    def _run_iv(
        self,
        contract: IVContract,
        *,
        significance_level: SignificanceLevel,
        fail_fast: bool,
    ) -> list[ValidationResult]:
        from econguard.validators.iv import (
            ExclusionValidator,
            FirstStageValidator,
            OveridentificationValidator,
        )

        validators: list[Any] = [
            FirstStageValidator(),
            ExclusionValidator(),
            OveridentificationValidator(),
        ]

        results: list[ValidationResult] = []
        for v in validators:
            r = v.run(self.data, significance_level=significance_level, contract=contract)
            results.append(r)
            if fail_fast and r.status == Verdict.INVALID:
                break
        return results
