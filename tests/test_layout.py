import pytest

from lib_cloud_api.layout import (
    apply_layout,
    find_coords_layout,
    find_vgl,
    to_bounding_boxes,
    to_regions,
)

PLACE = ('A fox and an umbrella in the snow. [{"id": "fox", "bbox": [500, 100, 900, 400], "desc": "a red fox"}, '
         '{"id": "umbrella", "bbox": [100, 500, 600, 900], "desc": "a red umbrella"}] <lora:style:0.8>')
EDITS = ('Rearrange the desk. [{"id": "mug", "from": "ref_image_0", "src_bbox": [600, 100, 900, 300], '
         '"tgt_bbox": [600, 700, 900, 900], "desc": "the mug"}, {"id": "pen", "from": "ref_image_1", '
         '"src_bbox": [100, 100, 200, 400], "tgt_bbox": null, "desc": ""}, {"id": "cactus", "from": "target", '
         '"src_bbox": null, "tgt_bbox": [100, 600, 400, 900], "desc": "a small cactus"}]')

FLUX31_T2I = {"category": "text-to-image", "inputs": [{"name": "prompt", "required": True}, {"name": "bounding_boxes", "type": "json"}]}
FLUX31_EDIT = {"category": "image-to-image", "inputs": [{"name": "prompt", "required": True}, {"name": "bounding_boxes", "type": "json"}]}
KREA_EDIT = {"category": "image-to-image", "inputs": [{"name": "prompt", "required": True}, {"name": "regions", "type": "json"}]}
FIBO2 = {"category": "text-to-image", "inputs": [{"name": "prompt"}, {"name": "vgl", "type": "json"}]}
FIBO1 = {"category": "text-to-image", "inputs": [{"name": "prompt", "required": True}, {"name": "structured_prompt", "type": "json"}]}
MOSS = {"category": "text-to-image", "inputs": [{"name": "prompt", "required": True}]}


def test_reads_the_layout_list_and_its_span():
    items, span = find_coords_layout(PLACE)
    assert [i["id"] for i in items] == ["fox", "umbrella"]
    assert PLACE[span[0]] == "[" and PLACE[span[1] - 1] == "]"


def test_reads_the_list_dynamic_prompts_stripped():
    stripped = ('Two boxes ["id": "fox", "bbox": [500, 100, 900, 400], "desc": "a fox, {red|orange}", '
                '"id": "tree", "bbox": [0, 0, 1000, 300], "desc": "a pine"] after')
    items, span = find_coords_layout(stripped)
    assert items == [{"id": "fox", "bbox": [500, 100, 900, 400], "desc": "a fox, {red|orange}"},
                     {"id": "tree", "bbox": [0, 0, 1000, 300], "desc": "a pine"}]
    assert stripped[span[1]:] == " after"


def test_no_layout():
    assert find_coords_layout("a plain prompt [with brackets]") == (None, None)


def test_place_boxes_become_fractions_top_left_origin():
    boxes, dropped = to_bounding_boxes(find_coords_layout(PLACE)[0], edit=False)
    assert boxes[0] == {"label": "fox", "description": "a red fox",
                        "box": {"x_min": 0.1, "y_min": 0.5, "x_max": 0.4, "y_max": 0.9}}
    assert not dropped


def test_box_edits_for_edit_models():
    boxes, dropped = to_bounding_boxes(find_coords_layout(EDITS)[0], edit=True)
    mug, pen, cactus = boxes
    assert mug["source_image_index"] == 0 and mug["source_box"]["x_min"] == 0.1 and mug["target_box"]["x_min"] == 0.7
    assert pen["source_image_index"] == 1 and "target_box" not in pen and pen["description"] == "pen"
    assert cactus == {"label": "cactus", "description": "a small cactus",
                      "box": {"x_min": 0.6, "y_min": 0.1, "x_max": 0.9, "y_max": 0.4}}
    assert not dropped


def test_text_to_image_drops_edits_from_references():
    boxes, dropped = to_bounding_boxes(find_coords_layout(EDITS)[0], edit=False)
    assert [b["label"] for b in boxes] == ["cactus"] and dropped == ["mug", "pen"]


def test_krea_regions_from_reference_boxes():
    regions, dropped = to_regions(find_coords_layout(EDITS)[0])
    assert regions[0] == {"image_idx": 0, "x": 0.1, "y": 0.6, "width": pytest.approx(0.2), "height": pytest.approx(0.3),
                          "note": "the mug", "label": "mug"}
    assert regions[1]["image_idx"] == 1 and dropped == ["cactus"]


def test_apply_moves_the_layout_out_of_the_prompt():
    r = apply_layout(FLUX31_T2I, PLACE)
    assert r.prompt == "A fox and an umbrella in the snow. <lora:style:0.8>"
    assert len(r.args["bounding_boxes"]) == 2
    assert r.uses == [("Regional Boxes layout", "bounding_boxes (2 boxes)")]
    assert apply_layout(FLUX31_EDIT, EDITS).args["bounding_boxes"][1]["source_image_index"] == 1
    assert apply_layout(KREA_EDIT, EDITS).args["regions"][0]["label"] == "mug"


def test_models_without_a_layout_field_keep_the_prompt():
    r = apply_layout(MOSS, PLACE)
    assert r.prompt == PLACE and not r.args


VGL = '{"short_description": "A red bicycle against a teal wall", "objects": [{"description": "bicycle", "relationship": "alone"}]}'


def test_vgl_prompt_goes_to_the_vgl_field():
    doc, rest = find_vgl(VGL + "  ")
    assert doc["short_description"].startswith("A red bicycle") and rest == ""
    r = apply_layout(FIBO2, VGL)
    assert r.args["vgl"]["objects"][0]["description"] == "bicycle" and r.prompt == ""
    r = apply_layout(FIBO2, VGL + " make it night")
    assert r.prompt == "make it night"


def test_structured_prompt_keeps_a_required_prompt():
    r = apply_layout(FIBO1, VGL)
    assert "structured_prompt" in r.args and r.prompt == "A red bicycle against a teal wall"


def test_other_json_prompts_are_not_vgl():
    assert find_vgl('{"summary": {"caption": "x"}, "items": []}') == (None, '{"summary": {"caption": "x"}, "items": []}')
