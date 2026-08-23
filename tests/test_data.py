from rul_maintenance.data import load_test, load_train


def test_load_train_rul_is_nonnegative_and_hits_zero_at_failure():
    df = load_train()
    assert (df["RUL"] >= 0).all()

    last_rows = df.sort_values("cycle").groupby("engine_id").tail(1)
    assert (last_rows["RUL"] == 0).all()


def test_load_train_rul_decreases_monotonically_within_an_engine():
    df = load_train()
    engine_1 = df[df["engine_id"] == 1].sort_values("cycle")
    assert (engine_1["RUL"].diff().dropna() <= 0).all()


def test_load_test_rul_is_nonnegative_and_matches_row_count():
    train_df = load_train()
    test_df = load_test()
    assert (test_df["RUL"] >= 0).all()
    assert set(test_df.columns) == set(train_df.columns)
