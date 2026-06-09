from amr_cil.methods.finetune import FineTune
from amr_cil.methods.types import MethodCapabilities


class JointTraining(FineTune):
    """Upper-bound baseline with explicitly privileged seen-data access."""

    capabilities = MethodCapabilities(
        families=frozenset({"upper_bound"}),
        can_access_seen_training_data=True,
    )
