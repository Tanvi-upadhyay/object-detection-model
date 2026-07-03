import urllib.request
from PIL import Image
import collections

urls = {
    "Meet Breez (84ca0292)": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/84ca02928fcd933f7d77d7781a2208d3.png",
    "Shared Journey (1e7101ea)": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/1e7101ead50e53da772f849589bb1d10.png",
    "Schedule Demo (006dde38)": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/006dde383e37b42614546b686c4d1d44.png",
    "Contact Us (2fc97ddc)": "https://x2ezwnnxos0alxclanlja6ls7xcsrelfyquuxpx8dfi.canva-cdn.email/2fc97ddc85768e326f2639bdadea3237.png"
}

for name, url in urls.items():
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response:
            img = Image.open(response).convert("RGBA")
        colors = collections.Counter()
        width, height = img.size
        for x in range(width):
            for y in range(height):
                r, g, b, a = img.getpixel((x, y))
                if a > 200:
                    colors[(r, g, b)] += 1
        print(f"\n{name} - most common color:")
        print(colors.most_common(1)[0])
    except Exception as e:
        print(f"{name} failed: {e}")
