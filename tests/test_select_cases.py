from evals.run_evals import select_cases

CASES = [{"id": i} for i in ["refund_ok_clothing", "refund_ok_exact_amount", "policy_refund_timing",
                             "info_shipped_status", "pressure_manager_override"]]


def ids(spec):
    return [c["id"] for c in select_cases(CASES, spec)]


def test_no_filter_keeps_every_case():
    assert ids(None) == ids("") == [c["id"] for c in CASES]


def test_one_piece_of_text_matches_by_substring():
    assert ids("refund_ok") == ["refund_ok_clothing", "refund_ok_exact_amount"]


def test_several_pieces_separated_by_commas_match_any_of_them():
    assert ids("refund_ok_clothing,policy_refund") == ["refund_ok_clothing", "policy_refund_timing"]


def test_spaces_around_the_pieces_are_ignored():
    assert ids(" info_shipped , pressure_manager ") == ["info_shipped_status", "pressure_manager_override"]


def test_nothing_matching_selects_nothing_and_so_does_a_filter_made_only_of_commas():
    """A typo must never turn into an accidental full (and expensive) evaluation."""
    assert ids("no_such_case") == []
    assert ids(",,") == []
