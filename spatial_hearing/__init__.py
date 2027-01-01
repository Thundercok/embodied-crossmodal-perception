"""Spatial hearing prototype for deaf and hard-of-hearing users.

Camera overlays place non-speech sounds at their direction of arrival and
anchor Vietnamese captions next to the face that is actually speaking.
Low-confidence words and events stay visibly marked.
"""

from spatial_hearing.doa import DirectionEstimate, estimate_direction, gcc_phat, srp_phat
from spatial_hearing.fusion import fuse_caption_confidence, fuse_event_confidence
from spatial_hearing.speaker import FaceObservation, select_active_speaker

__all__ = [
    "DirectionEstimate",
    "FaceObservation",
    "estimate_direction",
    "fuse_caption_confidence",
    "fuse_event_confidence",
    "gcc_phat",
    "select_active_speaker",
    "srp_phat",
]
