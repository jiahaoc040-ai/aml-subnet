"""Request/response format for the AML transaction-graph subnet."""
from typing import Dict, List, Optional

from bittensor import Synapse


class AMLDetection(Synapse):
    """One detection round.

    Request (filled by the validator):
    - round_id: unique id of this round's graph.
    - accounts: list of account ids (random hex, reshuffled every round).
    - transfers: list of [src_index, dst_index, amount, timestamp], where the
      indexes point into `accounts`, amount is in generic currency units and
      timestamp is seconds from the start of the observation window.
    - window_seconds: length of the observation window.

    Response (filled by the miner):
    - scores: account id -> suspicion score in [0, 1].
    """

    round_id: str
    accounts: List[str]
    transfers: List[List[float]]
    window_seconds: int

    scores: Optional[Dict[str, float]] = None

    def deserialize(self) -> Dict[str, float]:
        return self.scores or {}
