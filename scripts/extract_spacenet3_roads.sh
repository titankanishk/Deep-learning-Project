#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/datasets/SpaceNet3_Roads"
archives="$root/_archives"

declare -A expected_bytes=(
  [SN3_roads_train_AOI_2_Vegas.tar.gz]=26095997116
  [SN3_roads_train_AOI_2_Vegas_geojson_roads_speed.tar.gz]=1455786
  [SN3_roads_train_AOI_3_Paris.tar.gz]=5926340993
  [SN3_roads_train_AOI_3_Paris_geojson_roads_speed.tar.gz]=240348
  [SN3_roads_train_AOI_4_Shanghai.tar.gz]=25798592869
  [SN3_roads_train_AOI_4_Shanghai_geojson_roads_speed.tar.gz]=1707500
  [SN3_roads_train_AOI_5_Khartoum.tar.gz]=5264317699
  [SN3_roads_train_AOI_5_Khartoum_geojson_roads_speed.tar.gz]=498027
  [SN3_roads_test_public_AOI_2_Vegas.tar.gz]=8649042743
  [SN3_roads_test_public_AOI_3_Paris.tar.gz]=1970121708
  [SN3_roads_test_public_AOI_4_Shanghai.tar.gz]=8616714169
  [SN3_roads_test_public_AOI_5_Khartoum.tar.gz]=1680656186
)

for archive in "${!expected_bytes[@]}"; do
  path="$archives/$archive"
  if [[ ! -f "$path" ]]; then
    echo "Missing archive: $path" >&2
    exit 1
  fi
  actual=$(stat -c%s "$path")
  if [[ "$actual" != "${expected_bytes[$archive]}" ]]; then
    echo "Incomplete archive: $archive ($actual / ${expected_bytes[$archive]} bytes)" >&2
    echo "Run scripts/download_spacenet3_roads.sh to resume downloads." >&2
    exit 1
  fi
done

echo 'Checking all archive gzip streams.'
for archive in "${!expected_bytes[@]}"; do
  gzip -t "$archives/$archive"
done

extract_one() {
  local archive="$1" destination="$2"
  mkdir -p "$destination"
  tar -xzf "$archives/$archive" -C "$destination" --strip-components=1
}

for aoi in AOI_2_Vegas AOI_3_Paris AOI_4_Shanghai AOI_5_Khartoum; do
  extract_one "SN3_roads_train_${aoi}.tar.gz" "$root/train/$aoi"
  extract_one "SN3_roads_train_${aoi}_geojson_roads_speed.tar.gz" "$root/road_labels/$aoi"
  extract_one "SN3_roads_test_public_${aoi}.tar.gz" "$root/test/$aoi"
done
