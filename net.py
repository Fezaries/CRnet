"""Keep the original module path available to published .pkl checkpoints."""

from crnet.model import CooperationModule, ExpertModule, RelationModule

__all__ = ["CooperationModule", "ExpertModule", "RelationModule"]
