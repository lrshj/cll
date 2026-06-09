from amr_cil.methods.joint_training import JointTraining


def test_joint_training_declares_seen_training_access():
    assert JointTraining.capabilities.can_access_seen_training_data is True
