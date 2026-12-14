from vaani_pipecat.survey import Status, clinic_access_survey


def started():
    s = clinic_access_survey()
    s.apply({"consent": "yes"}, [])
    return s


def test_asks_in_order():
    s = clinic_access_survey()
    assert s.next_question().id == "consent"
    s.apply({"consent": "yes"}, [])
    assert s.next_question().id == "town"


def test_one_answer_can_fill_later_questions():
    """'Kisangani, it's me, my wife and three kids, two of them babies.'"""
    s = started()
    changed = s.apply({"town": "Kisangani", "household_size": 5, "children_under_5": "yes"}, [])
    assert changed == ["town", "household_size", "children_under_5"]
    assert s.answered_ahead == ["household_size", "children_under_5"]
    assert s.next_question().id == "child_vaccination"


def test_skip_logic():
    s = started()
    s.apply({"town": "Goma", "household_size": 2, "children_under_5": "no"}, [])
    assert s.next_question().id == "clinic_travel_time"


def test_declined_questions_are_not_asked_again():
    s = started()
    s.apply({"town": "Goma"}, ["household_size"])
    assert s.status["household_size"] == Status.DECLINED
    assert s.next_question().id == "children_under_5"


def test_refusing_consent_ends_the_interview():
    s = clinic_access_survey()
    s.apply({"consent": "no"}, [])
    assert s.complete
    assert s.next_question() is None


def test_corrections_replace_earlier_answers():
    s = started()
    s.apply({"household_size": 4}, [])
    assert s.apply({"household_size": 5}, []) == ["household_size"]
    assert s.answers["household_size"] == 5


def test_invalid_values_are_ignored():
    s = started()
    assert s.apply({"household_size": "a few", "children_under_5": "maybe", "nonsense": "x"}, []) == []
    assert s.next_question().id == "town"


def test_complete_after_every_applicable_question():
    s = started()
    s.apply({"town": "Goma", "household_size": 3, "children_under_5": "no",
             "clinic_travel_time": "an hour", "clinic_barrier": "cost"}, [])
    assert s.complete
    assert s.to_dict()["complete"] is True
