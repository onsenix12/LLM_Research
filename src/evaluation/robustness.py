"""
Code perturbations for robustness evaluation (variable renaming, dead code insertion).

Owner: Person C (Ops / Evaluation).
Input: Raw code string (or AST/tokens). Output: Perturbed code string (or same format).
"""

from typing import Any

# TODO: import re or ast for parsing/replacement when implementing.

# TODO: Optional - use ast module or tree-sitter for safer transformations.


class CodePerturber:
    """
    Applies semantics-preserving (or minimal) perturbations to source code
    to evaluate model robustness for authorship attribution.
    """

    def __init__(self, seed: int | None = None, **kwargs: Any) -> None:
        """
        Args:
            seed: Random seed for reproducible perturbations (e.g. which names to rename).
            **kwargs: Reserved for config (e.g. max renames, dead code templates).
        """
        self.seed = seed
        if seed is not None:
            # TODO: import random; random.seed(seed)
            pass
        pass

    def rename_variables(self, code: str) -> str:
        """
        Rename local variables to neutral names while preserving behavior.

        Input:
            code: Raw source code string (e.g. Python).

        Output:
            New code string with (a subset of) identifiers renamed (e.g. var1, var2, …)
            or to random but consistent names. Behavior should remain equivalent;
            only identifier names change.

        TODO (Person C): Implement variable renaming.
        - Option A: Use regex to find common variable patterns and replace with
          a mapping (old_name -> new_name), applying consistently everywhere.
        - Option B: Use ast.parse + ast.NodeVisitor to find all names (e.g. Assign targets,
          Name nodes), build a mapping for local names only, then ast.unparse with
          replaced names (or string replace with word boundaries).
        - Ensure same name is always replaced with the same new name (consistency).
        """
        pass

    def insert_dead_code(self, code: str) -> str:
        """
        Insert dead (unreachable or unused) code that does not change program behavior.

        Input:
            code: Raw source code string.

        Output:
            New code string with additional dead code (e.g. unused assignments,
            unreachable branches, or no-op blocks) so that the model sees more
            tokens/structure without changing semantics.

        TODO (Person C): Implement dead code insertion.
        - Option A: Append or prepend blocks that are never executed (e.g. after
          return or inside if False:).
        - Option B: Insert unused variable assignments (e.g. _ = 0) at safe points.
        - Option C: Use AST to insert dead branches (if False: ...) or no-op statements.
        - Prefer minimal insertion to avoid excessive length; document strategy in docstring.
        """
        pass
