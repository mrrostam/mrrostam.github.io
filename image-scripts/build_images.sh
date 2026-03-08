#!/bin/bash
# Compile TikZ .tex files to PNG for the blog.
# Usage: ./build_images.sh [file.tex]   (or no args to build all)
# Requires: pdflatex, pdf2svg or pdftoppm (poppler)

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IMG_DIR="$SCRIPT_DIR/../source/images"
DPI=300

build_one() {
    local tex="$1"
    local name=$(basename "$tex" .tex)
    local outdir="$SCRIPT_DIR/build"
    mkdir -p "$outdir"

    echo "Building $name..."
    pdflatex -interaction=nonstopmode -output-directory="$outdir" "$tex" > /dev/null 2>&1

    # Convention: topic_name.tex -> images/topic/name.png (first _ splits topic from name)
    local topic="${name%%_*}"
    local imgname="${name#*_}"
    local target_dir="$IMG_DIR/$topic"
    # If no underscore found, put in misc/
    if [ "$topic" = "$imgname" ]; then
        target_dir="$IMG_DIR/misc"
        imgname="$name"
    fi
    mkdir -p "$target_dir"

    # Convert PDF to PNG
    if command -v pdftoppm &> /dev/null; then
        pdftoppm -png -r $DPI -singlefile "$outdir/$name.pdf" "$outdir/$name"
        mv "$outdir/$name.png" "$target_dir/$imgname.png"
    elif command -v sips &> /dev/null; then
        sips -s format png "$outdir/$name.pdf" --out "$target_dir/$imgname.png" > /dev/null 2>&1
    else
        echo "  No converter found. Install poppler (brew install poppler) for pdftoppm."
        exit 1
    fi
    echo "  -> $target_dir/$imgname.png"
}

if [ -n "$1" ]; then
    build_one "$1"
else
    for tex in "$SCRIPT_DIR"/*.tex; do
        [ -f "$tex" ] && build_one "$tex"
    done
fi

echo "Done."
