#!/usr/bin/env bash
# Downloads FastPoseGait (https://github.com/KingJeHyeok/Fastgait) into Fastgait/, at the commit the project was made
# with; src/gcn_layers.py takes its graph layers from Fastgait/fastposegait (needed by pipeline_gcn and
# pipeline_fusion_extended). Fastgait/ is not part of this repository.
#
# Usage: ./get_fastgait.sh
set -euo pipefail
cd "$(dirname "$0")"

URL="https://github.com/KingJeHyeok/Fastgait.git"
COMMIT="0a4798236bccda7f19e5886345b5ba57aebc1d3c"

if [ ! -d Fastgait/.git ]; then
    git clone "$URL" Fastgait
fi
if ! git -C Fastgait cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
    git -C Fastgait fetch origin
fi
git -C Fastgait checkout --quiet "$COMMIT"
echo "Fastgait at $(git -C Fastgait rev-parse --short HEAD)"
