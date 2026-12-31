"""Check both models through the public Space with a reproducible PNG probe.
Run with Playwright, Chrome, NumPy and Pillow. This checks serving, not crop accuracy.
"""
from io import BytesIO
import numpy as np
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

URL = "https://ibbi-chouhan-hawi.static.hf.space/index.html"
# From app/local_cpu.predict() with the unchanged v1.0 model exports.
EXPECTED = {"paddy": ("Bd30", 21.91431), "mango": ("Banana Mango", 69.07368)}
image = BytesIO()
Image.new("RGB", (160, 90), (37, 98, 61)).save(image, "PNG")
out = Path("browser-test")
out.mkdir(exist_ok=True)
# Portrait regression test for the vertical-first resize path.
y, x = np.indices((1120, 504))
pattern = np.stack([(x*3+y*7)%256, (x+2*y)%256, (x*y)%256], axis=2)
portrait = BytesIO()
Image.fromarray(pattern.astype("uint8")).save(portrait, "PNG")
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.set_default_timeout(90000)
    response = page.goto(URL, wait_until="domcontentloaded")
    assert response.ok, response.status
    assert page.locator("#go").is_disabled()
    for crop, (label, score) in EXPECTED.items():
        page.locator("#" + crop).click()
        page.locator("#file").set_input_files(
            {"name": "probe.png", "mimeType": "image/png", "buffer": (image if crop == "paddy" else portrait).getvalue()}
        )
        assert page.locator("#result").is_hidden()
        page.locator("#go").click()
        page.locator("#go:enabled").wait_for()
        result = page.locator("#label").inner_text()
        print(crop, result, flush=True)
        assert result == label, result
        assert page.locator("#rank .line").count() == 3
        pct = float(page.locator("#rank b").first.inner_text().rstrip("%"))
        assert abs(pct - score) < 0.02, (pct, score)
        assert page.locator("#cam").get_attribute("src").startswith("data:image/png;")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        print(f"{crop}: {label} {pct:.2f}%, top 3 and activation map present", flush=True)
        page.screenshot(path=str(out / (crop + ".png")), full_page=True)
    browser.close()

