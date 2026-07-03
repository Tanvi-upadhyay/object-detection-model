import urllib.request
from PIL import Image
import os

urls = {
    "shared_arrow_blue.png": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/1e7101ead50e53da772f849589bb1d10.png",
    "demo_arrow_blue.png": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/006dde383e37b42614546b686c4d1d44.png"
}

output_dir = r"c:\Users\KIIT\object-detection\images"
os.makedirs(output_dir, exist_ok=True)

# Dark blue color: #0c2c57 (12, 44, 87)
target_color = (12, 44, 87)

for filename, url in urls.items():
    print(f"Downloading {filename}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        img = Image.open(response).convert("RGBA")
    
    # Recolor all pixels with alpha > 0
    pixels = img.load()
    width, height = img.size
    for x in range(width):
        for y in range(height):
            r, g, b, a = pixels[x, y]
            if a > 0:
                # Keep alpha, change color to target
                pixels[x, y] = (target_color[0], target_color[1], target_color[2], a)
                
    save_path = os.path.join(output_dir, filename)
    img.save(save_path, "PNG")
    print(f"Saved recolored image to {save_path}")
