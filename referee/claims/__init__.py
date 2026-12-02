"""Deterministic claim calculator: a claim as a reviewable spec, re-run on data. No model calls."""
from referee.claims.calc import CalcResult, ClaimSpec, compute, spec_from_dict, spec_to_dict

__all__ = ["CalcResult", "ClaimSpec", "compute", "spec_from_dict", "spec_to_dict"]
