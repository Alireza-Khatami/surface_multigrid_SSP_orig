import sys
import os

def extract_high_distortion(input_path=None, output_path=None):
    input_path  = input_path  or os.path.join(os.path.dirname(__file__), "dc_log.txt")
    output_path = output_path or os.path.join(os.path.dirname(__file__), "dc_high_distortion.txt")

    if not os.path.exists(input_path):
        print(f"[ERROR] Log file not found: {input_path}")
        sys.exit(1)

    lines = []
    with open(input_path, "r") as f:
        for line in f:
            if "[DC-HIGH-DISTORTION" in line:
                lines.append(line)

    with open(output_path, "w") as f:
        f.write(f"# Extracted from: {input_path}\n")
        f.write(f"# Total DC-HIGH-DISTORTION entries: {len(lines)}\n\n")
        f.writelines(lines)

    print(f"Found {len(lines)} high-distortion entries → {output_path}")

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    extract_high_distortion(inp, out)
