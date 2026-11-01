import pytest

from evalcontract import Contract


def test_contract_accepts_valid_declaration():
    c = Contract(groups="recording_id", order="start", factors=("load",))
    assert c.groups == "recording_id"
    assert c.factors == ("load",)


def test_contract_requires_group_column():
    with pytest.raises(ValueError):
        Contract(groups="")
