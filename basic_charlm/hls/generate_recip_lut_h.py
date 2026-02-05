step = 64.0 / 256
with open('recip_lut_data.h', 'w') as f:
    vals = [f"{1.0/(step*(i+1)):.6f}f" for i in range(256)]
    f.write(",\n    ".join(vals))