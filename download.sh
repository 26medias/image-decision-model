#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw
wider=https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/db171f1b7fedf4d3453e81297ff02f9915356d19/data
coco=https://s3.amazonaws.com/images.cocodataset.org
for url in "$wider"/{wider_face_split,WIDER_train,WIDER_val}.zip \
    "$coco/annotations/annotations_trainval2017.zip" "$coco/zips/val2017.zip"
do
    file="data/raw/${url##*/}"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 3 --output "$file.part" "$url"
        mv "$file.part" "$file"
    fi
done
sha256sum --check checksums.sha256
