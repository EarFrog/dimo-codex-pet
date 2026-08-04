#!/usr/bin/env bash

set -euo pipefail

pet_id="dimo-retina-sharp"
expected_sprite_sha256="a11cfe952b4292ed27270e0f1108dbd9a75ff12357575c1850b7d9557cbdb49f"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$script_dir/pet/$pet_id"
source_manifest="$source_dir/pet.json"
source_sprite="$source_dir/spritesheet-complete-row.png"
pets_root="${CODEX_HOME:-$HOME/.codex}/pets"
target_dir="$pets_root/$pet_id"

if [[ ! -f "$source_manifest" || ! -f "$source_sprite" ]]; then
  echo "Package is incomplete: pet.json or spritesheet is missing." >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  actual_sprite_sha256="$(sha256sum "$source_sprite" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  actual_sprite_sha256="$(shasum -a 256 "$source_sprite" | awk '{print $1}')"
else
  echo "A SHA-256 tool (sha256sum or shasum) is required." >&2
  exit 1
fi

if [[ "$actual_sprite_sha256" != "$expected_sprite_sha256" ]]; then
  echo "Sprite checksum mismatch. Re-download the repository before installing." >&2
  exit 1
fi

mkdir -p "$pets_root"

if [[ -d "$target_dir" ]]; then
  backup_dir="${target_dir}.backup-$(date +%Y%m%d-%H%M%S)"
  cp -R "$target_dir" "$backup_dir"
  echo "Existing Dimo pet backed up to:"
  echo "  $backup_dir"
fi

mkdir -p "$target_dir"
cp "$source_manifest" "$target_dir/pet.json"
cp "$source_sprite" "$target_dir/spritesheet-complete-row.png"

echo
echo "Dimo v1 Official was installed successfully."
echo "Open Codex > Settings > Pets, select Refresh, then choose Dimo v1 Official."
echo "Use /pet in a task if you need to wake the pet."
