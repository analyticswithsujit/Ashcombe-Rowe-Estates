"""Exact repeats are saved once; changed details are saved again."""

from src.leads import Lead, save_lead

BASE = dict(name="Asha", phone="07700900123", email="asha@example.com",
            journey="seller", postcode="GU1 3YD")


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_same_details_are_saved_once(tmp_path):
    path = tmp_path / "leads.jsonl"
    assert save_lead(Lead(**BASE), path)
    assert not save_lead(Lead(**BASE), path)
    assert not save_lead(Lead(**BASE | {"name": "asha", "phone": "+447700900123"}), path)
    assert len(lines(path)) == 1


def test_changed_details_are_saved_as_a_new_lead(tmp_path):
    path = tmp_path / "leads.jsonl"
    save_lead(Lead(**BASE), path)
    assert save_lead(Lead(**BASE | {"postcode": "GU5 7AQ"}), path)
    assert save_lead(Lead(**BASE | {"email": "other@example.com"}), path)
    assert len(lines(path)) == 3
