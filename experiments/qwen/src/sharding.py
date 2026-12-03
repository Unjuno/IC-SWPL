"""Deterministic evaluation partitioning; missing shards never imply success."""


def validate_index(count, index):
    if type(count) is not int or count < 1 or type(index) is not int or not 0 <= index < count:
        raise ValueError("invalid shard count/index")


def select_shard(rows, count, index):
    validate_index(count, index)
    if count > len(rows):
        raise ValueError("more shards than evaluation examples")
    return rows[index::count]


def validate_shard(expected_rows, observed, count, index, draws):
    if type(draws) is not int or draws < 1:
        raise ValueError("invalid draw count")
    expected = {(r["task"], r["id"], d) for r in select_shard(expected_rows, count, index)
                for d in range(draws)}
    actual = {(r["task"], r["id"], r["draw"]) for r in observed}
    if (actual != expected or len(actual) != len(observed)
            or any(type(r["draw"]) is not int or type(r["success"]) is not bool for r in observed)):
        raise ValueError("incomplete, duplicate, invalid or wrong-shard evaluation draws")
    return [{k: r[k] for k in ("task", "id", "draw", "success")} for r in observed]


def assemble_shards(expected_rows, shards, count, draws):
    validated = {}
    for index, observed in shards.items():
        validated[index] = validate_shard(expected_rows, observed, count, index, draws)
    missing = sorted(set(range(count)) - set(validated))
    if missing:
        return None, missing
    return [r for i in range(count) for r in validated[i]], []
