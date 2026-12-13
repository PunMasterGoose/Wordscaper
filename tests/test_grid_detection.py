import cv2
import numpy as np

from wordscaper.vision.grid import detect_grid


def synthetic_screenshot():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    xs = [91, 226, 360, 495]
    ys = [295, 430, 565]
    occupied = [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (0, 3), (2, 1), (2, 3)]
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (62, 61, 66), -1, cv2.LINE_AA)
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (48, 47, 52), 3, cv2.LINE_AA)
    return image


def test_detects_dynamic_grid_and_word_lengths():
    layout = detect_grid(synthetic_screenshot())
    assert (layout.rows, layout.cols, layout.occupied_count) == (3, 4, 8)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4]


def test_different_grid_dimensions_are_inferred_without_a_level_template():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    xs = [72, 182, 292, 402, 512]
    ys = [260, 370, 480, 590]
    occupied = {
        (0, 2),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
        (2, 0), (2, 2), (2, 4),
        (3, 2),
    }
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 99, y + 99), (62, 61, 66), -1, cv2.LINE_AA)
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (4, 5, 10)
    assert sorted(slot.length for slot in layout.slots) == [2, 2, 4, 5]


def test_keeps_empty_columns_as_real_crossword_gaps():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    # Entire middle column is empty. The two vertical words must not be joined.
    for x in (150, 420):
        for y in (295, 430, 565):
            cv2.rectangle(image, (x, y), (x + 124, y + 124), (62, 61, 66), -1, cv2.LINE_AA)
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (3, 3, 6)
    assert sorted(slot.length for slot in layout.slots) == [3, 3]
    assert {slot.direction for slot in layout.slots} == {"down"}


def test_detects_grid_at_native_ios_stream_resolution():
    image = cv2.resize(synthetic_screenshot(), (720, 1561), interpolation=cv2.INTER_LINEAR)
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (3, 4, 8)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4]


def test_threshold_sweep_handles_brighter_tile_theme():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(180 + 30 * y / height)
        image[y, :] = (shade, shade, shade)
    xs = [91, 226, 360, 495]
    ys = [295, 430, 565]
    occupied = [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (0, 3), (2, 1), (2, 3)]
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (130, 130, 130), -1, cv2.LINE_AA)
    layout = detect_grid(image)
    assert layout.occupied_count == 8
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4]


def test_failure_writes_grid_roi_and_threshold_diagnostics(tmp_path):
    image = np.full((1536, 709, 3), 180, dtype=np.uint8)
    debug_path = tmp_path / "grid_failure.png"
    try:
        detect_grid(image, failure_debug_image=debug_path)
    except ValueError as exc:
        assert "tested" in str(exc)
        assert str(debug_path) in str(exc)
    else:
        raise AssertionError("An empty screenshot should not produce a crossword.")
    assert debug_path.exists()
    debug = cv2.imread(str(debug_path))
    assert debug is not None and debug.size > 0


def synthetic_wordscapes_forest_screenshot():
    """Pale translucent crossword tiles over a busy forest-style background."""
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(21)
    noise = rng.normal(0, 10, (height, width))
    blue = 35 + 18 * np.sin(xx / 45) + 8 * np.cos(yy / 38) + noise * 0.35
    green = 85 + 38 * np.sin(xx / 57) + 22 * np.cos(yy / 71) + noise
    red = 28 + 20 * np.sin((xx + yy) / 75) + noise * 0.45
    image = np.stack((blue, green, red), axis=2).clip(0, 255).astype(np.uint8)

    centers_x = [55, 165, 263, 360, 457, 555, 653]
    centers_y = [335, 433, 531, 630, 726]
    occupied = {
        (0, 5), (1, 5),
        (2, 0), (2, 3), (2, 4), (2, 5), (2, 6),
        (3, 0), (3, 3), (3, 5),
        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
    }
    for row, col in occupied:
        cx, cy = centers_x[col], centers_y[row]
        cv2.rectangle(image, (cx - 46, cy - 44), (cx + 46, cy + 46), (15, 55, 50), -1)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.rectangle(mask, (cx - 38, cy - 45), (cx + 38, cy + 45), 255, -1)
        cv2.rectangle(mask, (cx - 45, cy - 38), (cx + 45, cy + 38), 255, -1)
        for dx in (-38, 38):
            for dy in (-38, 38):
                cv2.circle(mask, (cx + dx, cy + dy), 7, 255, -1)
        overlay = np.empty_like(image)
        overlay[:] = (215, 230, 225)
        alpha = (mask.astype(np.float32) / 255 * 0.83)[:, :, None]
        image = (image * (1 - alpha) + overlay * alpha).astype(np.uint8)

    # Some cells may already contain letters after earlier words were entered.
    for cx, cy, letter in ((360, 531, "A"), (263, 726, "B"), (555, 433, "L")):
        cv2.putText(
            image, letter, (cx - 17, cy + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 3, cv2.LINE_AA,
        )
    return image


def test_detects_pale_translucent_tiles_over_forest_background():
    image = synthetic_wordscapes_forest_screenshot()
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (5, 7, 15)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4, 4, 5]
    assert layout.detection_polarity == "bright"


def synthetic_partially_filled_wordscapes_board():
    """Level 13-like board with pale empty cells and green accepted cells."""
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(44)
    noise = rng.normal(0, 5, (height, width))
    # Muted, low-saturation forest background so the saturated green
    # completed-cell fill remains a distinct connected component.
    base = np.stack((
        75 + 8 * np.sin(xx / 47) + noise,
        95 + 10 * np.sin(yy / 63) + noise,
        98 + 8 * np.cos((xx + yy) / 71) + noise,
    ), axis=2).clip(0, 255).astype(np.uint8)

    centers_x = [67, 165, 262, 360, 458, 556, 654]
    centers_y = [360, 458, 556, 654, 752]
    pale = {
        (2, 0), (2, 3), (2, 4), (2, 6),
        (3, 0), (3, 3),
        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
    }
    green = {(0, 5), (1, 5), (2, 5), (3, 5)}
    for row, col in pale | green:
        cx, cy = centers_x[col], centers_y[row]
        x0, x1 = cx - 45, cx + 45
        y0, y1 = cy - 45, cy + 45
        if (row, col) in green:
            cv2.rectangle(base, (x0, y0), (x1, y1), (18, 205, 20), -1, cv2.LINE_AA)
            letter = {(0, 5): "L", (1, 5): "U", (2, 5): "S", (3, 5): "H"}[(row, col)]
            cv2.putText(
                base, letter, (cx - 18, cy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (250, 250, 250), 6, cv2.LINE_AA,
            )
        else:
            cv2.rectangle(base, (x0, y0), (x1, y1), (210, 225, 220), -1, cv2.LINE_AA)
    return base


def test_detects_prefilled_green_cells_and_remaining_pale_tiles():
    image = synthetic_partially_filled_wordscapes_board()
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (5, 7, 15)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4, 4, 5]
    assert sum(tile.filled for tile in layout.tiles.values()) == 4
    assert sum(not tile.filled for tile in layout.tiles.values()) == 11


def synthetic_wordscapes_board_with_this_and_revealed_i():
    """Newer layout: green THIS, one black revealed I, and icon-covered tiles."""
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(131)
    noise = rng.normal(0, 5, (height, width))
    image = np.stack((
        78 + 7 * np.sin(xx / 43) + noise,
        100 + 9 * np.sin(yy / 59) + noise,
        103 + 7 * np.cos((xx + yy) / 73) + noise,
    ), axis=2).clip(0, 255).astype(np.uint8)

    xs = [64, 150, 236, 322, 408, 494, 580, 666]
    ys = [282, 370, 458, 546, 632, 718]
    pale = {
        (0, 2), (1, 2),
        (2, 0), (2, 1), (2, 2),
        (3, 1), (3, 5), (3, 7),
        (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 7),
        (5, 5), (5, 7),
    }
    green = {(2, 4), (2, 5), (2, 6), (2, 7)}
    for row, col in pale | green:
        cx, cy = xs[col], ys[row]
        x0, y0, x1, y1 = cx - 40, cy - 40, cx + 40, cy + 40
        overlay = image.copy()
        if (row, col) in green:
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 205, 20), -1)
            image = overlay
            letter = {(2, 4): "T", (2, 5): "H", (2, 6): "I", (2, 7): "S"}[(row, col)]
            cv2.putText(
                image, letter, (cx - 15, cy + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 5, cv2.LINE_AA,
            )
        else:
            color = (215, 230, 225)
            alpha = 0.68 if (row, col) == (2, 0) else 0.84
            cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    # A revealed black I on a pale cell.
    cv2.putText(
        image, "I", (xs[1] - 8, ys[2] + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (5, 5, 5), 5, cv2.LINE_AA,
    )
    # Hint and butterfly art partially obscure two otherwise normal cells.
    cv2.circle(image, (xs[2], ys[0]), 22, (0, 220, 255), -1, cv2.LINE_AA)
    cv2.ellipse(image, (xs[1], ys[3]), (18, 28), -30, 0, 360, (20, 210, 30), -1)
    return image


def test_detects_new_layout_with_green_this_and_revealed_i():
    image = synthetic_wordscapes_board_with_this_and_revealed_i()
    layout = detect_grid(image)
    assert layout.occupied_count == 20
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 3, 4, 4, 4, 5]
    assert sum(tile.filled for tile in layout.tiles.values()) == 4

def synthetic_sparse_late_game_wordscapes_board():
    """Mostly solved board: three visible pale seeds and many green cells."""
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(314)
    noise = rng.normal(0, 5, (height, width))
    image = np.stack((
        78 + 7 * np.sin(xx / 43) + noise,
        100 + 9 * np.sin(yy / 59) + noise,
        103 + 7 * np.cos((xx + yy) / 73) + noise,
    ), axis=2).clip(0, 255).astype(np.uint8)

    xs = [64, 150, 236, 322, 408, 494, 580, 666]
    ys = [286, 372, 458, 544, 630, 716]
    # After HIT is accepted, only two pale cells remain visible.
    # Green completed cells must supply the other lattice anchors.
    pale = {(0, 2), (1, 2)}
    green = {
        (2, 0), (2, 1), (2, 4), (2, 5), (2, 6), (2, 7),
        (3, 1), (3, 5), (3, 7),
        (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 7),
        (5, 5), (5, 7),
    }
    for row, col in pale:
        cx, cy = xs[col], ys[row]
        overlay = image.copy()
        cv2.rectangle(
            overlay, (cx - 40, cy - 40), (cx + 40, cy + 40),
            (215, 230, 225), -1,
        )
        image = cv2.addWeighted(overlay, 0.84, image, 0.16, 0)

    # The fourth pale tile is obscured by a butterfly. Only separated edge
    # strips remain visible, so it cannot become a square threshold contour.
    cx, cy = xs[2], ys[2]
    for offset in (-35, 35):
        cv2.rectangle(
            image, (cx + offset - 3, cy - 19),
            (cx + offset + 3, cy + 19), (215, 230, 225), -1,
        )
        cv2.rectangle(
            image, (cx - 19, cy + offset - 3),
            (cx + 19, cy + offset + 3), (215, 230, 225), -1,
        )
    cv2.ellipse(image, (cx - 12, cy - 2), (17, 28), 25, 0, 360, (35, 35, 205), -1)
    cv2.ellipse(image, (cx + 12, cy - 2), (17, 28), -25, 0, 360, (35, 35, 205), -1)
    cv2.line(image, (cx, cy - 13), (cx, cy + 15), (20, 20, 20), 4)

    letters = {
        (2, 0): "H", (2, 1): "I", (2, 4): "T", (2, 5): "H", (2, 6): "I", (2, 7): "S",
        (3, 1): "T", (3, 5): "I", (3, 7): "I",
        (4, 1): "S", (4, 2): "I", (4, 3): "G", (4, 4): "H",
        (4, 5): "T", (4, 7): "G", (5, 5): "S", (5, 7): "H",
    }
    for row, col in green:
        cx, cy = xs[col], ys[row]
        cv2.rectangle(
            image, (cx - 40, cy - 40), (cx + 40, cy + 40),
            (18, 205, 20), -1,
        )
        cv2.putText(
            image, letters[(row, col)], (cx - 18, cy + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 5, cv2.LINE_AA,
        )
    return image


def test_detects_sparse_late_game_board_with_only_three_pale_seeds():
    image = synthetic_sparse_late_game_wordscapes_board()
    layout = detect_grid(image)

    assert (layout.rows, layout.cols, layout.occupied_count) == (6, 8, 20)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 3, 4, 4, 4, 5]
    assert sum(tile.filled for tile in layout.tiles.values()) == 17
    assert sum(not tile.filled for tile in layout.tiles.values()) == 3

def synthetic_post_hit_board_with_forest_false_edges():
    """One icon-covered tile plus two bright foliage edges near empty cells."""
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(314)
    noise = rng.normal(0, 5, (height, width))
    image = np.stack((
        78 + 7 * np.sin(xx / 43) + noise,
        100 + 9 * np.sin(yy / 59) + noise,
        103 + 7 * np.cos((xx + yy) / 73) + noise,
    ), axis=2).clip(0, 255).astype(np.uint8)

    xs = [64, 150, 236, 322, 408, 494, 580, 666]
    ys = [286, 372, 458, 544, 630, 716]
    pale = {(2, 0)}
    green = {
        (0, 2), (1, 2),
        (2, 1), (2, 2), (2, 4), (2, 5), (2, 6), (2, 7),
        (3, 1), (3, 5), (3, 7),
        (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 7),
        (5, 5), (5, 7),
    }
    letters = {
        (0, 2): "H", (1, 2): "I",
        (2, 1): "I", (2, 2): "T", (2, 4): "T", (2, 5): "H",
        (2, 6): "I", (2, 7): "S",
        (3, 1): "T", (3, 5): "I", (3, 7): "I",
        (4, 1): "S", (4, 2): "I", (4, 3): "G", (4, 4): "H",
        (4, 5): "T", (4, 7): "G", (5, 5): "S", (5, 7): "H",
    }
    for row, col in pale | green:
        cx, cy = xs[col], ys[row]
        if (row, col) in green:
            cv2.rectangle(
                image, (cx - 40, cy - 40), (cx + 40, cy + 40),
                (18, 205, 20), -1, cv2.LINE_AA,
            )
            cv2.putText(
                image, letters[(row, col)], (cx - 18, cy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 5, cv2.LINE_AA,
            )
        else:
            cv2.rectangle(
                image, (cx - 40, cy - 40), (cx + 40, cy + 40),
                (215, 230, 225), -1, cv2.LINE_AA,
            )
            # A butterfly obscures the tile face, but its square perimeter remains.
            cv2.ellipse(image, (cx - 12, cy - 2), (17, 28), 25, 0, 360, (35, 35, 205), -1)
            cv2.ellipse(image, (cx + 12, cy - 2), (17, 28), -25, 0, 360, (35, 35, 205), -1)
            cv2.line(image, (cx, cy - 13), (cx, cy + 15), (20, 20, 20), 4)

    # These two L-shaped highlights are bright enough to fool an aggregate
    # edge score, but they are foliage, not square tile faces.
    for row, col in ((1, 1), (1, 5)):
        cx, cy = xs[col], ys[row]
        cv2.rectangle(
            image, (cx - 38, cy - 38), (cx + 38, cy - 32),
            (215, 230, 225), -1,
        )
        cv2.rectangle(
            image, (cx - 38, cy - 38), (cx - 32, cy + 38),
            (215, 230, 225), -1,
        )
        cv2.ellipse(
            image, (cx - 8, cy + 5), (18, 22), 15, 0, 360,
            (165, 190, 170), -1,
        )
    return image


def test_post_hit_board_rejects_foliage_edges_without_losing_icon_covered_tile():
    image = synthetic_post_hit_board_with_forest_false_edges()
    layout = detect_grid(image)

    detected = sorted(
        (cell.row, cell.col, tile.filled)
        for cell, tile in layout.tiles.items()
    )
    assert (layout.rows, layout.cols, layout.occupied_count) == (6, 8, 20), detected
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 3, 4, 4, 4, 5], detected
    assert sum(tile.filled for tile in layout.tiles.values()) == 19, detected
    assert sum(not tile.filled for tile in layout.tiles.values()) == 1, detected

def test_green_anchor_fallback_recovers_last_butterfly_tile(monkeypatch):
    import wordscaper.vision.grid as grid

    image = synthetic_post_hit_board_with_forest_false_edges()
    # The live final tile has a dark border and a smaller yellow butterfly.
    # Keep the pale face visible as a square but invalidate bright-edge
    # assumptions that are appropriate for ordinary empty tiles.
    cx, cy = 64, 458
    cv2.rectangle(image, (cx-40, cy-40), (cx+40, cy+40), (15, 15, 15), -1)
    cv2.rectangle(image, (cx-34, cy-34), (cx+34, cy+34), (215, 230, 225), -1)
    cv2.ellipse(image, (cx-7, cy-3), (8, 20), -25, 0, 360, (30, 215, 240), -1)
    cv2.ellipse(image, (cx+7, cy-3), (8, 20), 25, 0, 360, (30, 215, 240), -1)

    # Force the standard detectors to fail so the new fallback itself is tested.
    monkeypatch.setattr(grid, "_layout_from_boxes", lambda *args: (None, float("-inf")))
    monkeypatch.setattr(grid, "_layout_from_bright_boxes", lambda *args: (None, float("-inf")))
    layout = grid.detect_grid(image)
    assert layout.detection_threshold == "green-anchors"
    assert (layout.rows, layout.cols, layout.occupied_count) == (6, 8, 20)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 3, 4, 4, 4, 5]
    assert sum(tile.filled for tile in layout.tiles.values()) == 19
    assert [(cell.row, cell.col) for cell, tile in layout.tiles.items() if not tile.filled] == [(2, 0)]



def test_fast_edge_refinement_matches_exhaustive_reference():
    from wordscaper.vision.grid import _refine_bright_tile_center, _tile_edge_metrics
    rng = np.random.default_rng(31415)
    for size in (43, 80, 125):
        gray = rng.integers(0,256,(220,220),dtype=np.uint8)
        saturation = rng.integers(0,256,gray.shape,dtype=np.uint8)
        for x,y in ((110,110),(50,60),(30,30)):
            radius = max(6, round(size*.14))
            best = None
            for dy in range(-radius,radius+1,2):
                for dx in range(-radius,radius+1,2):
                    cx,cy=x+dx,y+dy
                    m = _tile_edge_metrics(gray,saturation,cx,cy,size)
                    if m is None:
                        continue
                    score = m["edge"] + .03*m["inside"] + .01*m["p25"] - .02*m["saturation"]
                    if best is None or score > best[0]:
                        best = (score,cx,cy,m)
            assert _refine_bright_tile_center(gray,saturation,x,y,size) == (
                None if best is None else best[1:]
            )


def test_mixed_green_row_preserves_surrounding_pale_crossword():
    from wordscaper.vision.grid import _mixed_green_layout, GridDetectionConfig
    image = np.full((1561,720,3),(45,120,65),np.uint8)
    rows = (".#.#...", "WEEKS..", ".#.#.#.", "...####", ".....#.")
    for r,row in enumerate(rows):
        for c,char in enumerate(row):
            if char == ".":
                continue
            x,y = round(67+97.7*c),round(305+97.7*r)
            color = (18,210,20) if char != "#" else (215,230,215)
            cv2.rectangle(image,(x-45,y-45),(x+45,y+45),color,-1)
            if char != "#":
                cv2.putText(image,char,(x-24,y+23),cv2.FONT_HERSHEY_SIMPLEX,
                            2,(255,255,255),5,cv2.LINE_AA)
    layout = _mixed_green_layout(image,GridDetectionConfig())
    assert layout is not None
    assert layout.occupied_count == 15
    assert sum(t.filled for t in layout.tiles.values()) == 5
    assert sorted(s.length for s in layout.slots) == [3,3,4,4,5]
