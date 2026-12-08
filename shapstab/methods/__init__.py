"""Candidate methods. This is the only place agents add code.

Each method subclasses shapstab.engine.method_api.Method and is registered
here under a unique name, e.g.

    from .my_method import MyMethod
    REGISTRY = {MyMethod.name: MyMethod}
"""

from .rank_intervals import RankIntervals

REGISTRY: dict = {RankIntervals.name: RankIntervals}
