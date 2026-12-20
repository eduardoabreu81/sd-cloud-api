import pytest

from lib_cloud_api.pricing import estimate, money, parse_pricing, resolution_px


@pytest.mark.parametrize("label,px", [("1K", 1024), ("0.5K", 512), ("1.5K", 1536), ("2k", 2048), ("768 × 768", 768),
                                      ("1080p", 1080), ("1MP", 1024), ("4MP", 2048), ("square_hd", None)])
def test_resolution_px(label, px):
    assert resolution_px(label) == px


def test_first_megapixel_then_extra():
    price = parse_pricing("The first processed megapixel will cost $0.07. Each additional megapixel will cost $0.03")
    assert price == {"kind": "mp_first", "first": 0.07, "extra": 0.03}
    assert estimate(price, width=1024, height=768, images=1) == pytest.approx(0.07)
    assert estimate(price, width=1344, height=768, images=2) == pytest.approx(0.20)  # 1.03 MP counts as 2


def test_per_image_with_resolution_multipliers():
    text = ("Your request will cost $0.08 per image. For $1.00, you can run this model 12 times. 2K and 4K outputs "
            "will be charged at 1.5 times and 2 times the standard rate, respectively. 0.5K (512px) resolution "
            "outputs will be charged at 0.75 times the standard rate.")
    price = parse_pricing(text)
    assert price["kind"] == "image" and price["usd"] == 0.08
    assert price["mult"] == {"2K": 1.5, "4K": 2.0, "0.5K": 0.75}
    assert estimate(price, width=1024, height=1024, images=1, args={"resolution": "2K"}) == pytest.approx(0.12)
    assert estimate(price, width=1024, height=1024, images=4, args={"resolution": "1K"}) == pytest.approx(0.32)


def test_megapixel_rate_by_mode_uses_the_effective_mode():
    text = ("Your request will cost $0.0075 per megapixel in TURBO mode, $0.015 per megapixel in BALANCED mode, "
            "or $0.025 per megapixel in QUALITY mode.")
    price = parse_pricing(text)
    assert price["kind"] == "by_mode" and price["unit"] == "mp"
    est = estimate(price, width=2048, height=2048, images=1, args={"rendering_speed": "QUALITY"})
    assert est == pytest.approx(0.025 * 2048 * 2048 / 1e6)


def test_unknown_mode_prices_at_the_dearest():
    price = parse_pricing("Each image costs $0.18 with Express, $0.27 with Standard, and $0.36 with Premium.")
    assert estimate(price, width=1024, height=1024, images=1, args={}) == pytest.approx(0.36)
    assert estimate(price, width=1024, height=1024, images=1, args={"mode": "standard"}) == pytest.approx(0.27)


def test_quality_words_and_underscored_enum_values():
    text = ("Your request will cost $0.008 per image with Very Low, $0.03 with Low, $0.06 with Medium, and $0.22 "
            "with High quality. The image size does not change the price.")
    price = parse_pricing(text)
    assert price["usd"] == {"very low": 0.008, "low": 0.03, "medium": 0.06, "high": 0.22}
    assert estimate(price, width=512, height=512, images=1, args={"quality": "very_low"}) == pytest.approx(0.008)


def test_table_by_resolution_picks_the_covering_tier():
    text = "Your request will cost $0.03 at 1K, $0.06 at 2K, and $0.28 at 4K per image."
    price = parse_pricing(text)
    assert price["usd"] == {"1K": 0.03, "2K": 0.06, "4K": 0.28}
    assert estimate(price, width=1344, height=768, images=1) == pytest.approx(0.06)
    assert estimate(price, width=1344, height=768, images=1, args={"resolution": "4K"}) == pytest.approx(0.28)
    table = parse_pricing("Pricing per output image is $0.0311 at 768 × 768, $0.035 at 1K, and $0.14 at 4K.")
    assert table["usd"] == {"768": 0.0311, "1K": 0.035, "4K": 0.14}


def test_per_request_counts_calls_not_images():
    price = parse_pricing("Your request will cost $0.01 per request.")
    assert estimate(price, width=1024, height=1024, images=4, calls=1) == pytest.approx(0.01)


@pytest.mark.parametrize("text", [
    "Text tokens (per 1M): $5.00 input, $1.25 cached, $10.00 output.",
    "Your request will cost $0.08 per started 24 megapixels of output with Adjust V2, White Balance, or Colorize.",
    "You will be charged per compute second.",
    "",
    None,
])
def test_unpriced_notes(text):
    assert parse_pricing(text) is None


def test_money():
    assert money(0.0123) == "$0.012"
    assert money(0.48) == "$0.48"
