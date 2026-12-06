"""Typed sensor availability; transport text never decides retry policy."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class TransformAvailability:
    category: str
    target_frame: str
    source_frame: str
    requested_stamp_ns: int
    latest_stamp_ns: int
    ros_now_ns: int
    map_epoch: int
    reason: str
    purpose: str = 'map_projection'
    fixed_frame: str = ''
    target_stamp_ns: int = 0

    @property
    def recoverable(self):
        return self.category in ('TF_EXTRAPOLATION', 'TF_TEMPORARILY_MISSING', 'TF_STALE')

    def to_dict(self):
        return asdict(self)


class EvidenceUnavailable(ValueError):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__(evidence.category + ': ' + evidence.reason)
