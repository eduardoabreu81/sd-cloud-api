"""The price of a whole Generate click, and whether to ask before spending it."""

from __future__ import annotations

from .mapping import ForgeInputs, effective_args, map_native
from .pricing import estimate, money


def run_estimate(model: dict, price: dict | None, *, tab: str, width: int, height: int, batch_size: int,
                 batch_count: int, options: dict | None = None, limit: float = 0.25,
                 price_note: str = "This provider lists no price this extension can read; check the model page.") -> dict:
    """{"usd", "images", "confirm", "message"} for batch_count x batch_size pictures (or videos).

    Ask when the estimate is above `limit`, and when there is no estimate for more than one picture: a model without
    a price note can still be dear, and a batch multiplies whatever it costs. A video without an estimate always
    asks: a single clip can cost dollars.
    """
    video = model.get("output") == "video"
    images = max(1, int(batch_size)) * max(1, int(batch_count))
    mapping = map_native(model, ForgeInputs(tab=tab, width=int(width), height=int(height), batch_size=int(batch_size),
                                            init_images=1, extra_images=0))
    args = effective_args(model, {**mapping.args, **(options or {})})
    one = estimate(price, width=int(width), height=int(height), images=int(batch_size),
                   calls=mapping.calls, args=args)
    title = model.get("title", model.get("endpoint_id", "this model"))
    noun = "video" if video else "picture"
    plural = f"1 {noun}" if images == 1 else f"{images} {noun}s"
    if video:
        from .pricing import video_seconds

        seconds = video_seconds(args, model)
        if seconds:
            plural += f" of {seconds:g} s" if images == 1 else f" of {seconds:g} s each"
    if one is None:
        return {"usd": None, "images": images, "confirm": images > 1 or video,
                "message": f"{plural} with {title}. {price_note}"}
    usd = one * max(1, int(batch_count))
    over = usd > limit
    message = f"{plural} with {title}: about {money(usd)}" + (f", above your {money(limit)} limit." if over else ".")
    return {"usd": usd, "images": images, "confirm": over, "message": message}
