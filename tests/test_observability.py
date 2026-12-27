from src.observability import TurnMetrics, turn_cost


def test_cost_uses_prices_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT", "0.30")
    monkeypatch.setenv("LLM_PRICE_OUTPUT", "2.50")
    assert turn_cost(TurnMetrics(input_tokens=1_000_000, output_tokens=1_000_000)) == 2.8


def test_no_price_means_no_cost(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT", "")
    assert turn_cost(TurnMetrics(input_tokens=10)) is None
