import math


def generate_anchors(
    feature_size: int,
    image_size: float,
    scales: list[float],
    aspect_ratios: list[float],
) -> list[list[float]]:
  """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
  stride = image_size / feature_size
  anchors: list[list[float]] = []

  for i in range(feature_size):  # row (y-axis)
    cy = (i + 0.5) * stride
    for j in range(feature_size):  # column (x-axis)
      cx = (j + 0.5) * stride
      for scale in scales:
        for ratio in aspect_ratios:
          w = scale * math.sqrt(ratio)
          h = scale / math.sqrt(ratio)
          x1 = cx - w / 2.0
          y1 = cy - h / 2.0
          x2 = cx + w / 2.0
          y2 = cy + h / 2.0
          anchors.append([x1, y1, x2, y2])

  return anchors
