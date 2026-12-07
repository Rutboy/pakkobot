def test_benchmark_uses_prices_for_selected_model():
    from pakko.model_profiles import MODEL_PROFILES

    candidate = MODEL_PROFILES["gpt-5.4"].benchmark_settings()
    assert candidate["openai_model"] == "gpt-5.4"
    assert candidate["openai_input_price_usd_per_million"] == 2.50
    assert candidate["openai_output_price_usd_per_million"] == 15.00
