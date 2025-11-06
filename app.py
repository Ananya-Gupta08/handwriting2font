import io, os, zipfile, tempfile, sys, math, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageFont, ImageDraw
import cv2
import streamlit as st
from skimage import measure

# Try FontForge (optional)
try:
    import fontforge  # type: ignore
    FONTFORGE_AVAILABLE = True
except Exception:
    FONTFORGE_AVAILABLE = False


# -----------------------------
# Utility: clean + binarize
# -----------------------------
def prep_binary(img_pil: Image.Image, invert=True):
    # Convert to grayscale and adaptive threshold
    g = img_pil.convert("L")
    arr = np.array(g)
    # Normalize lighting
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    thr = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 7)
    # Optional invert to make "ink"=white foreground for some ops
    if not invert:
        thr = 255 - thr
    return thr  # ink=white on black background


# -----------------------------
# Segment characters by contours
# Assumption: user writes roughly in rows.
# We'll block-split into lines, then sort left->right.
# -----------------------------
def segment_characters(bin_img, min_area=60):
    """
    Returns list of (x,y,w,h) boxes sorted roughly in reading order.
    """
    # Ensure white=ink for contour detection using RETR_EXTERNAL on white blobs
    # bin_img currently has ink=white (255), background=black (0)
    cnts, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            boxes.append((x, y, w, h))

    # Sort by y (top to bottom), and inside rows by x
    # We'll cluster by baseline using a simple line-height threshold
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))

    # Group into rows using y proximity
    rows = []
    for b in boxes:
        placed = False
        for row in rows:
            # If b's top is near row's baseline (within ~40px or 0.8*avg h), group
            avg_y = np.mean([rb[1] for rb in row])
            if abs(b[1] - avg_y) < 0.6 * np.mean([rb[3] for rb in row] + [b[3], 24]):
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    # Sort each row by x; then flatten
    ordered = []
    for row in rows:
        row = sorted(row, key=lambda b: b[0])
        ordered.extend(row)

    return ordered


# -----------------------------
# Map detected boxes to label order
# Expecting exactly 62 glyphs: A-Z (26), a-z (26), 0-9 (10)
# If more, we pick best 62 by size; if fewer, we fill blanks.
# -----------------------------
LABELS = (
    [chr(i) for i in range(ord('A'), ord('Z') + 1)] +
    [chr(i) for i in range(ord('a'), ord('z') + 1)] +
    [chr(i) for i in range(ord('0'), ord('9') + 1)]
)

def map_boxes_to_labels(boxes):
    # If more than needed, keep the biggest 62 (area); still preserve reading order among picked
    if len(boxes) > len(LABELS):
        # rank by area
        areas = [(i, b[2] * b[3]) for i, b in enumerate(boxes)]
        idxs = sorted(areas, key=lambda x: x[1], reverse=True)[:len(LABELS)]
        keep = set(i for i, _ in idxs)
        filtered = [b for i, b in enumerate(boxes) if i in keep]
        # re-sort filtered by reading order (y then x)
        filtered = sorted(filtered, key=lambda b: (b[1], b[0]))
        boxes = filtered
    # If fewer, we'll pad later
    return boxes


# -----------------------------
# Extract normalized glyph image (padding + resize to box)
# -----------------------------
def extract_glyph(bin_img, box, upm=1000, em_size=900):
    """
    Given a binary image and (x,y,w,h), crop, pad, and resize to standard glyph canvas.
    Returns a PIL grayscale image with white ink on black background (for autotrace).
    """
    x, y, w, h = box
    crop = bin_img[y:y+h, x:x+w]
    # add padding
    pad = int(0.20 * max(w, h)) + 2
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    # Normalize size to an EM box bitmap canvas (for export)
    # Keep aspect; target max dimension ~ 900px
    scale = (em_size) / max(crop.shape[0], crop.shape[1])
    new_w = max(1, int(crop.shape[1] * scale))
    new_h = max(1, int(crop.shape[0] * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Place centered on square canvas (em_size x em_size)
    canvas = np.zeros((em_size, em_size), dtype=np.uint8)
    oy = (em_size - new_h) // 2
    ox = (em_size - new_w) // 2
    canvas[oy:oy+new_h, ox:ox+new_w] = resized

    # Convert to PIL with white ink
    pil = Image.fromarray(canvas)
    return pil


# -----------------------------
# Build TTF using FontForge (autoTrace from bitmap)
# -----------------------------
def build_ttf_from_bitmaps(bitmap_map, font_name="MyHandwriting", ascent=800, descent=200, width=900):
    """
    bitmap_map: dict {char: PIL.Image (grayscale, white ink on black)}
    """
    if not FONTFORGE_AVAILABLE:
        raise RuntimeError("FontForge not available")

    tmpdir = Path(tempfile.mkdtemp(prefix="glyphs_"))
    # Save PNGs
    png_paths = {}
    for ch, img in bitmap_map.items():
        p = tmpdir / f"glyph_{ord(ch)}.png"
        img.save(p)
        png_paths[ch] = str(p)

    font = fontforge.font()
    font.encoding = "UnicodeFull"
    font.fontname = font_name.replace(" ", "")
    font.familyname = font_name
    font.fullname = f"{font_name} Regular"
    font.ascent = ascent
    font.descent = descent
    em = ascent + descent
    font.em = em

    for ch, png_path in png_paths.items():
        g = font.createChar(ord(ch))
        g.width = width
        g.importImage(png_path)   # import bitmap into glyph
        g.autoTrace()             # vectorize (potrace inside FF)
        # Optionally auto simplify
        g.simplify()
        g.removeOverlap()

    out_ttf = Path(tempfile.gettempdir()) / f"{font_name.replace(' ', '')}_{int(time.time())}.ttf"
    font.generate(str(out_ttf))
    return str(out_ttf)


# -----------------------------
# Fallback: Build a BMFont (PNG atlas + .fnt descriptor)
# -----------------------------
def build_bitmap_font(bitmap_map, font_name="MyHandwritingBM", cell=96, padding=8, cols=16):
    """
    Creates a single PNG atlas and a simple text .fnt (AngelCode) mapping.
    Many game engines/design tools can use BMFont.
    """
    glyphs = sorted(bitmap_map.items(), key=lambda kv: ord(kv[0]))
    rows = math.ceil(len(glyphs) / cols)
    atlas_w = cols * cell
    atlas_h = rows * cell
    atlas = Image.new("L", (atlas_w, atlas_h), color=0)

    char_positions = {}
    for idx, (ch, img) in enumerate(glyphs):
        # Fit into cell (preserve aspect)
        g = ImageOps.invert(img.convert("L"))  # BMFont expects white=ink; invert
        g = ImageOps.contain(g, (cell - 2*padding, cell - 2*padding))
        # paste centered
        r = idx // cols
        c = idx % cols
        x0 = c * cell + (cell - g.width)//2
        y0 = r * cell + (cell - g.height)//2
        atlas.paste(g, (x0, y0))
        char_positions[ch] = (x0, y0, g.width, g.height, r, c)

    # Save atlas
    out_dir = Path(tempfile.mkdtemp(prefix="bmfont_"))
    atlas_path = out_dir / f"{font_name}.png"
    atlas.save(atlas_path)

    # Build simple monospaced advance
    line_h = cell
    xadvance = cell - 2

    # Write .fnt (text format)
    fnt_path = out_dir / f"{font_name}.fnt"
    with open(fnt_path, "w", encoding="utf-8") as f:
        f.write(f"info face=\"{font_name}\" size={cell} bold=0 italic=0 charset=\"\" unicode=1 stretchH=100 smooth=1 aa=1 padding=0,0,0,0 spacing=1,1\n")
        f.write(f"common lineHeight={line_h} base={int(0.8*line_h)} scaleW={atlas_w} scaleH={atlas_h} pages=1 packed=0\n")
        f.write(f"page id=0 file=\"{atlas_path.name}\"\n")
        f.write(f"chars count={len(char_positions)}\n")
        for ch, (x, y, w, h, r, c) in char_positions.items():
            f.write(f"char id={ord(ch)}   x={x}   y={y}    width={w}    height={h}    xoffset=0    yoffset=0    xadvance={xadvance}    page=0    chnl=15\n")

    # Zip for download
    zip_path = out_dir / f"{font_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(atlas_path, atlas_path.name)
        z.write(fnt_path, fnt_path.name)
    return str(zip_path)


# -----------------------------
# Main pipeline
# -----------------------------
def process_sheet(pil_img, font_name="MyHandwriting"):
    """
    Returns: path to .ttf (if fontforge) or .zip (bmfont)
    """
    bin_img = prep_binary(pil_img, invert=True)       # ink=white
    boxes = segment_characters(bin_img)
    boxes = map_boxes_to_labels(boxes)

    # If count doesn't match, pad with blanks
    glyph_map = {}
    em = 1000
    for i, lbl in enumerate(LABELS):
        if i < len(boxes):
            glyph_img = extract_glyph(bin_img, boxes[i], upm=em, em_size=900)
        else:
            glyph_img = Image.new("L", (900, 900), color=0)  # blank
        glyph_map[lbl] = glyph_img

    # Build font
    if FONTFORGE_AVAILABLE:
        return build_ttf_from_bitmaps(glyph_map, font_name=font_name), "ttf"
    else:
        return build_bitmap_font(glyph_map, font_name=f"{font_name}_Bitmap"), "zip"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Handwrite2Font", page_icon="✍️", layout="centered")
st.title("✍️ Handwrite2Font — Turn Your Handwriting into a Font")

st.markdown(
"""
**Instructions**
1) On a plain white sheet, neatly write **A–Z**, **a–z**, and **0–9** in rows with decent spacing.  
2) Click a photo (top-down, good lighting) or scan it.  
3) Upload the image below.  
4) Click **Generate Font**.

> If FontForge is installed, you’ll get a **.TTF**.  
> Otherwise, you’ll get a **bitmap font pack (.zip)** with a PNG atlas + `.fnt` descriptor.
"""
)

uploaded = st.file_uploader("Upload your handwriting image (PNG/JPG)", type=["png", "jpg", "jpeg"])
col1, col2 = st.columns(2)
with col1:
    font_name = st.text_input("Font name", value="MyHandwriting")
with col2:
    st.caption("Tip: write clearly with even spacing; avoid touching letters.")

if uploaded:
    image_bytes = uploaded.read()
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    st.image(pil, caption="Preview of uploaded sheet", use_column_width=True)

    if st.button("Generate Font", type="primary"):
        with st.spinner("Processing and building your font…"):
            try:
                out_path, kind = process_sheet(pil, font_name=font_name.strip() or "MyHandwriting")
                data = Path(out_path).read_bytes()
                if kind == "ttf":
                    st.success("✅ TTF generated!")
                    st.download_button("⬇️ Download .TTF", data=data, file_name=f"{font_name}.ttf", mime="font/ttf")
                    st.markdown("**Install:** double-click to install (Win/macOS) → then use in any editor.")
                else:
                    st.success("✅ Bitmap font pack generated!")
                    st.download_button("⬇️ Download .zip", data=data, file_name=f"{font_name}_Bitmap.zip", mime="application/zip")
                    st.markdown("Includes PNG atlas + `.fnt` (AngelCode) descriptor.")
            except Exception as e:
                st.error(f"Processing failed: {e}")
                st.info("Tips: ensure high-contrast image, clear spacing, and try again.")
else:
    st.info("Upload a clear image to begin.")
