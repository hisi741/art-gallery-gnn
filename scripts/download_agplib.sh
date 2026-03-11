#!/bin/bash
# Download AGPLIB benchmark instances (AGP2009a)
# Source: http://www.ic.unicamp.br/~cid/Problem-instances/Art-Gallery/

set -e

BASE_URL="http://www.ic.unicamp.br/~cid/Problem-instances/Art-Gallery/AGPVG"
OUT_DIR="${1:-raw_agplib}"

echo "Downloading AGPLIB AGP2009a benchmark to $OUT_DIR ..."

for CLASS in simplerand orthorand rvk; do
    mkdir -p "$OUT_DIR/$CLASS"
    echo "  Downloading $CLASS instances..."
    for i in $(seq -w 0001 0300); do
        URL="$BASE_URL/agp2009a-${CLASS}/agp2009a-${CLASS}-${i}.pol"
        FILE="$OUT_DIR/$CLASS/agp2009a-${CLASS}-${i}.pol"
        if [ ! -f "$FILE" ]; then
            curl -sS -o "$FILE" "$URL" 2>/dev/null || true
        fi
    done
    N=$(ls "$OUT_DIR/$CLASS/"*.pol 2>/dev/null | wc -l)
    echo "    Downloaded $N files"
done

echo ""
echo "Done. Convert to .npz with:"
echo "  python scripts/convert_unicamp.py \\"
echo "      --input_dir $OUT_DIR/simplerand \\"
echo "      --output_dir data/agplib_simplerand"
