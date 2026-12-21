

def test_long_descriptions_shrink_to_whole_sentences():
    from lib_cloud_api.slots_ui import INFO_LIMIT, short_info

    long = "Output size in megapixels for the standard edit. Ignored for precise edits. " + "x " * 80
    assert short_info(long) == "Output size in megapixels for the standard edit. Ignored for precise edits."
    terse = "Generation mode. quality gives the best balance, speed is the fastest, cost is the cheapest, and max wins."
    assert short_info(terse).startswith("Generation mode. quality gives") and short_info(terse).endswith("…")
    assert short_info("Short one.") == "Short one."
    one = "word " * 60
    assert len(short_info(one)) <= INFO_LIMIT and short_info(one).endswith("…")
