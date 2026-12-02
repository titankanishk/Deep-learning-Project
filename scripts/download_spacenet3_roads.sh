#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/datasets/SpaceNet3_Roads"
archives="$root/_archives"
base='https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs'
mkdir -p "$archives"

files=(
  SN3_roads_train_AOI_2_Vegas.tar.gz
  SN3_roads_train_AOI_2_Vegas_geojson_roads_speed.tar.gz
  SN3_roads_train_AOI_3_Paris.tar.gz
  SN3_roads_train_AOI_3_Paris_geojson_roads_speed.tar.gz
  SN3_roads_train_AOI_4_Shanghai.tar.gz
  SN3_roads_train_AOI_4_Shanghai_geojson_roads_speed.tar.gz
  SN3_roads_train_AOI_5_Khartoum.tar.gz
  SN3_roads_train_AOI_5_Khartoum_geojson_roads_speed.tar.gz
  SN3_roads_test_public_AOI_2_Vegas.tar.gz
  SN3_roads_test_public_AOI_3_Paris.tar.gz
  SN3_roads_test_public_AOI_4_Shanghai.tar.gz
  SN3_roads_test_public_AOI_5_Khartoum.tar.gz
)

for file in "${files[@]}"; do
  echo "Downloading/resuming $file"
  curl --fail --location --connect-timeout 30 --max-time 900 \
    --retry 8 --retry-all-errors --continue-at - \
    --output "$archives/$file" "$base/$file"
done

echo 'All 12 SpaceNet Roads archives downloaded.'
