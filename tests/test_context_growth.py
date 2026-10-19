from evals.context_growth import read_calls, summarize
from shopdesk.tracing import Tracer


def write_trace(tmp_path, name, token_counts):
    tracer = Tracer(run_id=name, directory=tmp_path)
    for step, tokens in enumerate(token_counts, start=1):
        tracer.event("model_call", step=step, input_tokens=tokens, output_tokens=50)
    return str(tracer.path)


def test_calls_are_read_in_order_across_customer_turns(tmp_path):
    paths = [write_trace(tmp_path, "turn1", [2200, 2400]), write_trace(tmp_path, "turn2", [2700])]
    assert read_calls(paths) == [(1, 1, 2200, 50), (1, 2, 2400, 50), (2, 1, 2700, 50)]


def test_the_summary_separates_the_fixed_part_from_the_growth():
    s = summarize([(1, 1, 2000, 50), (1, 2, 2200, 50), (2, 1, 2400, 50), (2, 2, 2600, 50)])
    assert s["first_call"] == 2000 and s["last_call"] == 2600 and s["total_input"] == 9200
    assert round(s["fixed_share"], 3) == round(8000 / 9200, 3)
    assert round(s["growth_per_call"], 1) == 200.0


def test_an_empty_run_summarizes_to_nothing():
    assert summarize([]) == {}
