import re

file_path = r"c:\Users\KIIT\object-detection\newsletter.html"

with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# Let's define the replacements we want to perform.
# We will find background-color declarations in styles and add a linear-gradient background-image.
# E.g., background-color:#eaf5fe -> background-color:#eaf5fe;background-image:linear-gradient(#eaf5fe,#eaf5fe)
# E.g., background-color:#0c2c57 -> background-color:#0c2c57;background-image:linear-gradient(#0c2c57,#0c2c57)
# E.g., background-color:#f0f1f5 -> background-color:#f0f1f5;background-image:linear-gradient(#f0f1f5,#f0f1f5)

# Wait, we only want to do this inside style attributes in the HTML body (not in the <style> tags).
# But wait, doing it globally in style attributes is perfectly fine.
# Let's target: style="... background-color:#XXXXXX; ..." or similar.
# A regex search:
def replacer(match):
    style_content = match.group(1)
    # Check if background-color is present
    bg_match = re.search(r'background-color:\s*(#[0-9a-fA-F]{3,8})', style_content)
    if bg_match:
        color = bg_match.group(1)
        # If it doesn't already have background-image or linear-gradient
        if 'linear-gradient' not in style_content:
            # Insert background-image:linear-gradient(color, color);
            # Let's insert it right after the background-color declaration
            start, end = bg_match.span()
            new_style = (
                style_content[:end] + 
                f";background-image:linear-gradient({color},{color})" + 
                style_content[end:]
            )
            return f'style="{new_style}"'
    return match.group(0)

# Replace all style="..."
updated_content = re.sub(r'style="([^"]*)"', replacer, content)

with open(file_path, "w", encoding="utf-8") as f:
    f.write(updated_content)

print("Background gradients applied successfully!")
