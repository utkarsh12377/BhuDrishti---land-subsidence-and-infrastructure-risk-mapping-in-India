import bhudrishti


def test_version_is_set():
    assert bhudrishti.__version__.count(".") == 2
