"""The fixed-input arithmetic: what every model call carries, and when the specialists could save tokens."""
from evals import prompt_sizes
from evals.prompt_sizes import savings, sizes, tokens_of


def test_the_sizes_cover_the_single_agent_each_specialist_and_one_router_call():
    table = sizes()
    assert set(table) == {"single agent", "orders", "policy", "refunds", "model router (per message)"} and all(v > 0 for v in table.values())


def test_orders_and_policy_calls_carry_about_half_the_fixed_input_and_refunds_a_little_less_than_the_single_agent():
    table = sizes()
    assert table["orders"] < 0.6 * table["single agent"] and table["policy"] < 0.6 * table["single agent"]
    assert 0.7 * table["single agent"] < table["refunds"] < table["single agent"]


def test_the_model_router_call_is_small_next_to_a_specialist_call():
    table = sizes()
    assert table["model router (per message)"] < table["orders"] / 3


def test_the_savings_are_plain_arithmetic():
    table = {"single agent": 2000, "orders": 1000, "policy": 900, "refunds": 1800, "model router (per message)": 200}
    assert savings(table, 3) == {"orders": {"rules": 3000, "model": 2800}, "policy": {"rules": 3300, "model": 3100},
                                 "refunds": {"rules": 600, "model": 400}}
    assert savings(table, 1)["refunds"] == {"rules": 200, "model": 0}                            # one call: the router eats the whole saving


def test_the_estimate_uses_four_characters_per_token_like_the_agent_does():
    assert tokens_of("x" * 400) == 100 and tokens_of("") == 1


def test_the_report_prints_both_tables_and_follows_the_calls_setting(capsys):
    prompt_sizes.main([])
    three = capsys.readouterr().out
    prompt_sizes.main(["--calls", "6"])
    six = capsys.readouterr().out
    assert "FIXED INPUT PER MODEL CALL" in three and "if the specialist makes 3 model calls" in three and "vs the single agent" in three
    assert "if the specialist makes 6 model calls" in six and three != six
