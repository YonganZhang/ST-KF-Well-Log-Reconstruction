#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p raw
get_kgs_file() {
  if [ ! -f "raw/$1" ]; then
    curl -fsSL --max-time 600 --retry 2 "$2" -o "raw/$1.part"
    echo "$3  raw/$1.part" | sha256sum -c -
    mv "raw/$1.part" "raw/$1"
  fi
  echo "$3  raw/$1" | sha256sum -c -
}
get_kgs_file 2022.zip https://www.kgs.ku.edu/PRS/Scans/Log_Summary/2022.zip 251b2732ceb32be4845a13232000712b6fc7476cc0ff3e992ae061ab63809eea
# This index is updated periodically. Keep the downloaded snapshot.
get_kgs_file ks_las_files.zip https://www.kgs.ku.edu/PRS/Ora_Archive/ks_las_files.zip 2dcb6b4c56f87cae7707e2284c08c78ba86ff39160852330ff566cdfbd385681
