"""Convention measured by this run; see convention_probe.json."""
INFERRED_SCALE = 'norm1000'
INFERRED_ORDER = 'xyxy'

def to_standard_box(raw_box, img_w, img_h):
    from lab25.probe import convert_with
    return convert_with(raw_box, img_w, img_h, INFERRED_SCALE, INFERRED_ORDER)
