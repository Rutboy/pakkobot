def test_experimental_model_profile_uses_its_own_pricing_and_preserves_luna_default():
    from evals.run import PROFILES

    candidate = PROFILES["tools-gpt54"]
    assert candidate["openai_model"] == "gpt-5.4"
    assert candidate["openai_input_price_usd_per_million"] == 2.50
    assert candidate["openai_output_price_usd_per_million"] == 15.00
    assert "openai_model" not in PROFILES["tools-ordinary"]
