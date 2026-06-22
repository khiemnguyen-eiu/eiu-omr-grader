from extract_answers import Observation, is_marked, merge_observations, parse_question_number


def test_mark_detection():
    assert is_marked("x")
    assert is_marked("✓")
    assert not is_marked("")


def test_question_number():
    assert parse_question_number("100") == 100
    assert parse_question_number("No") is None


def test_merge_complete():
    records = merge_observations(
        [Observation(1, ("b",), 1), Observation(2, ("d",), 1)],
        expected_questions=2,
    )
    assert [record.answer for record in records] == ["b", "d"]
    assert all(record.status == "ok" for record in records)


def test_merge_missing_and_multiple():
    records = merge_observations(
        [Observation(1, (), 1), Observation(2, ("a", "c"), 1)],
        expected_questions=2,
    )
    assert records[0].status == "missing"
    assert records[1].status == "multiple"
