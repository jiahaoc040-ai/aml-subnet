import typing

from bittensor import Synapse


class AMLGraph(Synapse):
    """One detection task.

    Request (validator -> miner):
    - round_id: round counter, for logs.
    - graph_b64: the transaction graph, compressed numpy arrays in base64
      (see aml/encoding.py): n, src, dst, amt (USD), ts (seconds in window).
    - n_accounts: number of accounts; the answer must have exactly this length.

    Response (miner -> validator):
    - scores_b64: one float32 suspicion score per account, base64 numpy array.
      Only the ranking matters. Missing, wrong length or NaN scores 0 for the round.
    """

    round_id: int
    graph_b64: str
    n_accounts: int
    scores_b64: typing.Optional[str] = None
