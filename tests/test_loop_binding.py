"""Call arguments must respect lexical loop bindings (PHY-12)."""

from tests.conftest import capture_output


def test_nested_call_uses_outer_loop_index() -> None:
    output = capture_output("""def f(): ℝ:
    a = [3.0,5.0]
    for i : ℕ(2):
        for j : ℕ(2):
            print(a[i])
    return 0.0
f()
""")
    values = [float(line.split()[0]) for line in output.splitlines()]
    assert values == [3.0, 3.0, 5.0, 5.0, 0.0]


def test_loop_index_does_not_leak_into_other_loops() -> None:
    output = capture_output("""def f(): ℝ:
    for i : ℕ(2):
        print(i)
    for j : ℕ(1):
        print(i)
    return 0.0
f()
""")
    values = [complex(line.split()[0]) for line in output.splitlines()]
    assert values == [0, 1, 1j, 0]
