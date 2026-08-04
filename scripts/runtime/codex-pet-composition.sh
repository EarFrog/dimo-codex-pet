#!/bin/zsh

set -euo pipefail

readonly user_home="${HOME:?HOME is not set}"
readonly state_file="${user_home}/.codex/.codex-global-state.json"
readonly backup_file="${user_home}/.codex/.codex-global-state.json.before-dimo-css-material"
readonly config_file="${user_home}/.codex/config.toml"
readonly sprite_file="${user_home}/.codex/pets/dimo-retina-sharp/spritesheet.png"
readonly app_bundle="/Applications/ChatGPT.app"
readonly app_plist="${app_bundle}/Contents/Info.plist"
readonly atom_name="avatar-overlay-force-non-native-rendering"

tmp_file=""

cleanup() {
  if [[ -n "${tmp_file}" && -e "${tmp_file}" ]]; then
    rm -f -- "${tmp_file}"
  fi
}

trap cleanup EXIT HUP INT TERM

usage() {
  print -r -- "Usage: ${0:t} status | enable-offline | rollback-offline"
}

fail() {
  print -ru2 -- "Error: $*"
  exit 1
}

app_is_running() {
  ps -axo pid=,command= | awk -v executable="${app_bundle}/Contents/MacOS/ChatGPT" '
    $2 == executable {
      found = 1
    }
    END {
      exit(found ? 0 : 1)
    }
  '
}

require_tools() {
  command -v jq >/dev/null 2>&1 || fail "jq is required."
}

require_stopped_app() {
  if app_is_running; then
    print -ru2 -- "Codex is running. Its in-memory persisted-atom host would overwrite an external JSON edit."
    print -ru2 -- "Use the supported live control instead: Help → Internal Debug → Pet → Force CSS pet material."
    print -ru2 -- "Alternatively, quit Codex completely and run this command again."
    exit 2
  fi
}

read_atom() {
  if [[ ! -f "${state_file}" ]]; then
    print -r -- "<state file missing>"
    return
  fi

  jq -r --arg atom "${atom_name}" '
    if (."electron-persisted-atom-state" | type) == "object"
       and (."electron-persisted-atom-state" | has($atom))
    then ."electron-persisted-atom-state"[$atom]
    else "<missing>"
    end
  ' "${state_file}"
}

print_status() {
  require_tools

  local app_version="<not installed>"
  local app_build="<not installed>"
  local running="no"
  local selected="<missing>"
  local overlay_open="<missing>"

  if [[ -f "${app_plist}" ]]; then
    app_version="$(plutil -extract CFBundleShortVersionString raw -o - "${app_plist}" 2>/dev/null || print -r -- "<unknown>")"
    app_build="$(plutil -extract CFBundleVersion raw -o - "${app_plist}" 2>/dev/null || print -r -- "<unknown>")"
  fi

  if app_is_running; then
    running="yes"
  fi

  if [[ -f "${config_file}" ]]; then
    selected="$(sed -nE 's/^[[:space:]]*selected-avatar-id[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "${config_file}" | tail -n 1)"
    [[ -n "${selected}" ]] || selected="<missing>"
  fi

  if [[ -f "${state_file}" ]]; then
    overlay_open="$(jq -r 'if has("electron-avatar-overlay-open") then ."electron-avatar-overlay-open" else "<missing>" end' "${state_file}")"
  fi

  print -r -- "app_version=${app_version}"
  print -r -- "app_build=${app_build}"
  print -r -- "app_running=${running}"
  print -r -- "force_css_pet_material=$(read_atom)"
  print -r -- "selected_avatar=${selected}"
  print -r -- "overlay_open=${overlay_open}"

  if [[ -f "${sprite_file}" ]]; then
    local width
    local height
    width="$(sips -g pixelWidth "${sprite_file}" 2>/dev/null | awk '/pixelWidth:/ {print $2}')"
    height="$(sips -g pixelHeight "${sprite_file}" 2>/dev/null | awk '/pixelHeight:/ {print $2}')"
    print -r -- "sprite_dimensions=${width}x${height}"
    print -r -- "sprite_sha256=$(shasum -a 256 "${sprite_file}" | awk '{print $1}')"
  else
    print -r -- "sprite_dimensions=<sprite missing>"
    print -r -- "sprite_sha256=<sprite missing>"
  fi
}

enable_offline() {
  require_tools
  require_stopped_app
  [[ -f "${state_file}" ]] || fail "State file not found: ${state_file}"
  jq empty "${state_file}" || fail "State file is not valid JSON: ${state_file}"

  if [[ ! -e "${backup_file}" ]]; then
    cp -p -- "${state_file}" "${backup_file}"
    print -r -- "Created backup: ${backup_file}"
  else
    print -r -- "Keeping existing backup: ${backup_file}"
  fi

  tmp_file="$(mktemp "${state_file}.tmp.XXXXXX")"
  jq --arg atom "${atom_name}" '
    (."electron-persisted-atom-state" //= {})
    | ."electron-persisted-atom-state"[$atom] = true
  ' "${state_file}" > "${tmp_file}"
  jq empty "${tmp_file}"
  chmod "$(stat -f '%Lp' "${state_file}")" "${tmp_file}"
  mv -f -- "${tmp_file}" "${state_file}"
  tmp_file=""

  print -r -- "Enabled ${atom_name}=true."
  print -r -- "Start Codex, then confirm the Internal Debug Pet status says CSS (forced)."
}

rollback_offline() {
  require_tools
  require_stopped_app
  [[ -f "${state_file}" ]] || fail "State file not found: ${state_file}"
  [[ -f "${backup_file}" ]] || fail "Backup not found: ${backup_file}"
  jq empty "${state_file}" || fail "State file is not valid JSON: ${state_file}"
  jq empty "${backup_file}" || fail "Backup is not valid JSON: ${backup_file}"

  tmp_file="$(mktemp "${state_file}.tmp.XXXXXX")"
  if jq -e --arg atom "${atom_name}" '
    (."electron-persisted-atom-state" | type) == "object"
    and (."electron-persisted-atom-state" | has($atom))
  ' "${backup_file}" >/dev/null; then
    jq --arg atom "${atom_name}" --slurpfile backup "${backup_file}" '
      (."electron-persisted-atom-state" //= {})
      | ."electron-persisted-atom-state"[$atom]
          = $backup[0]."electron-persisted-atom-state"[$atom]
    ' "${state_file}" > "${tmp_file}"
  else
    jq --arg atom "${atom_name}" '
      del(."electron-persisted-atom-state"[$atom])
    ' "${state_file}" > "${tmp_file}"
  fi

  jq empty "${tmp_file}"
  chmod "$(stat -f '%Lp' "${state_file}")" "${tmp_file}"
  mv -f -- "${tmp_file}" "${state_file}"
  tmp_file=""

  print -r -- "Restored only ${atom_name} to its backed-up state."
  print -r -- "No unrelated Codex settings were rolled back."
}

case "${1:-}" in
  status)
    print_status
    ;;
  enable-offline)
    enable_offline
    ;;
  rollback-offline)
    rollback_offline
    ;;
  *)
    usage
    exit 64
    ;;
esac
