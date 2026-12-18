#!/bin/bash
# Launch the Optuna drivers of a run*_search.sh catalogue.
#
# A search block already carries '-m' and its sweeper settings; this adds only
# what the catalogue does not carry: the GPU and a private sweep directory. Each
# block becomes one long-lived nohup'd driver, so every block in the file starts
# on this host at once: select a few with --only and pin them with --gpu, one
# invocation per GPU.
#
# Usage (from the repository root):
#   bash scripts/experiments/submit_search.sh --list    scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_search.sh
#   bash scripts/experiments/submit_search.sh --dry-run scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_search.sh
#   bash scripts/experiments/submit_search.sh --only nconst16 --gpu 0 scripts/experiments/hls4ml/px_py_pz_e/rundeepsets_search.sh
#
#   --list           list the blocks in the catalogue and exit
#   --dry-run        print the full commands without running anything; it needs
#                    neither the env nor the data
#   --only <sel>     comma-separated label substrings ('symm_so2', 'nconst150')
#                    or 1-based indices; default is every block in the file
#   --gpu <i>        rewrite trainer.devices to this GPU
#   --tag <t>        suffix for this driver's log name and sweep directory. Several
#                    drivers may sweep one study at once (the optuna sweeper opens
#                    it with load_if_exists); where they share logs/, a tag per
#                    driver keeps the second from moving the first one's live log
#                    aside, and two that start in the same second from sharing a
#                    sweep directory. See submit_search_ngt.sh.
#
# Extra hydra overrides after the file name are appended to every driver; hydra
# takes the last of a duplicated override, so they win over the file's value.
#
# A block that selects a feature set with data.features must name its study
# database with hydra.sweeper.storage too, or the whole file is refused before
# anything is created or launched: see check_features_storage below.
set -eu

# shellcheck source=scripts/experiments/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

only=""
dry=0
list=0
gpu=""
tag=""

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry=1; shift ;;
        --list) list=1; shift ;;
        --only) only="${2:?--only needs a value}"; shift 2 ;;
        --gpu) gpu="${2:?--gpu needs an index}"; shift 2 ;;
        --tag) tag="${2:?--tag needs a value}"; shift 2 ;;
        --) shift; break ;;
        -*) echo "unknown option: $1" >&2; exit 2 ;;
        *) break ;;
    esac
done

usage="usage: submit_search.sh [--list|--dry-run] [--only sel] [--gpu i] [--tag t]"
usage="$usage <run*_search.sh> [overrides...]"
file=${1:?$usage}
shift || true
extra="$*"

read_catalogue "$file" search

if [ "$list" -eq 1 ]; then
    printf "%-3s %-34s %-30s %-9s %s\n" "#" "block" "hparams_search" "n_trials" "max_epochs"
    i=0
    while IFS= read -r cmd; do
        i=$((i + 1))
        printf "%-3s %-34s %-30s %-9s %s\n" "$i" \
            "$(block_label "$cmd")" \
            "$(field "$cmd" 'hparams_search')" \
            "$(field "$cmd" 'hydra\.sweeper\.n_trials')" \
            "$(field "$cmd" 'trainer\.max_epochs')"
    done <<EOF
$cmds
EOF
    exit 0
fi

load_env "$dry"

# PYTHON=/path/to/env/bin/python3 skips activation; --dry-run needs no env.
PYTHON=${PYTHON:-python3}
[ "$dry" -eq 1 ] || require_imports "$PYTHON" "hydra, optuna"

stem=$(catalogue_stem "$file")
logdir="logs/searches/$stem"
sweep_ts=$(date +%Y-%m-%d_%H-%M-%S)
[ "$dry" -eq 1 ] || mkdir -p "$logdir"

# The storage URL of one config: the hparams_search config a block selects, or the
# base config that one inherits.
storage_in_file() {
    grep -oE "^[[:space:]]*storage:[[:space:]]*\S+" "$1" | head -1 | awk '{print $2}' || true
}

# A block that names its own storage wins over its config, as it does for every
# duplicated hydra override: a feature-set catalogue names its database on the
# command line, one study name serving every feature set.
storage_of() {
    local hp f s d base
    # Quoted twice in the catalogues: hydra's grammar wants the '=' of '?timeout=600'
    # inside quotes of its own, and the driver is launched through bash -c, which
    # strips the outer pair and hands the inner pair through.
    s=$(field "$1" 'hydra\.sweeper\.storage')
    s=${s#\"}; s=${s%\"}; s=${s#\'}; s=${s%\'}
    if [ -n "$s" ]; then printf "%s" "$s"; return 0; fi
    hp=$(field "$1" 'hparams_search')
    f="configs/hparams_search/${hp}.yaml"
    if [ -z "$hp" ] || [ ! -f "$f" ]; then return 0; fi
    s=$(storage_in_file "$f")
    if [ -z "$s" ]; then
        # A defaults entry is group-relative or from the group root; try both.
        while IFS= read -r d; do
            for base in "$(dirname "$f")" "configs/hparams_search"; do
                if [ -f "$base/$d.yaml" ]; then s=$(storage_in_file "$base/$d.yaml"); fi
                if [ -n "$s" ]; then break 2; fi
            done
        done <<EOF
$(grep -oE '^[[:space:]]*-[[:space:]]*[A-Za-z0-9_/]+$' "$f" | awk '{print $2}')
EOF
    fi
    printf "%s" "$s"
}

# A block that chooses a feature set but leaves the storage to the config would
# append its trials to the default feature set's study of the same name: the study name is
# built from the regime alone and knows nothing of data.features.
check_features_storage() {
    local dataset
    if [ -z "$(field "$1" 'data\.features')" ]; then return 0; fi
    if [ -n "$(field "$1" 'hydra\.sweeper\.storage')" ]; then return 0; fi
    dataset=$(field "$1" 'experiment')
    echo "error: $(block_label "$1") sets data.features but no hydra.sweeper.storage," >&2
    echo "       so its trials would silently join the default feature set's study of" >&2
    echo "       the same name. Give the block (or the command line) a storage URL of" >&2
    echo "       its own, e.g. hydra.sweeper.storage='sqlite:///logs/optuna/${dataset%%/*}/<label>/<model>.db?timeout=600'." >&2
    exit 2
}

# Checked over every selected block first, so an unpaired one refuses the file
# rather than leaving half its drivers running against the wrong database.
i=0
while IFS= read -r cmd; do
    i=$((i + 1))
    selected "$i" "$(block_label "$cmd")" || continue
    check_features_storage "$cmd${extra:+ $extra}"
done <<EOF
$cmds
EOF

# Create each sqlite study database serially before any driver starts: drivers
# racing optuna's alembic bootstrap on a missing file die seconds in with
# 'UNIQUE constraint failed: alembic_version.version_num'. Idempotent.
if [ "$dry" -eq 0 ]; then
    printf "%s\n" "$cmds" | while IFS= read -r c; do storage_of "$c"; echo; done |
        sort -u | grep -v '^$' | while IFS= read -r url; do
        case "$url" in
            sqlite:///*)
                path=${url#sqlite:///}
                # SQLAlchemy strips the URLs' '?timeout=600' busy timeout
                # itself; this check needs the bare path to find the file.
                path=${path%%\?*}
                if [ ! -f "$path" ]; then
                    mkdir -p "$(dirname "$path")"
                    echo "initialising study database: $path"
                    "$PYTHON" -c 'import optuna,sys; optuna.storages.RDBStorage(sys.argv[1])' "$url"
                fi ;;
        esac
    done
fi

i=0
while IFS= read -r cmd; do
    i=$((i + 1))
    label=$(block_label "$cmd")
    selected "$i" "$label" || continue
    cmd=$(place_block "$cmd" "$gpu")

    # Private sweep dir per driver: hydra's second-resolution timestamp collides
    # when several start together, merging their outputs.
    sweep=" hydra.sweep.dir=logs/searches/multiruns/${sweep_ts}_${label}${tag:+_$tag}"
    full="$PYTHON $cmd$sweep${extra:+ $extra}"

    n_sub=$((n_sub + 1))
    if [ "$dry" -eq 1 ]; then
        echo "[$i/$n_total] $full"
        echo
        continue
    fi
    echo "[$i/$n_total] starting driver: $label"
    # Keep the previous log: it is the evidence of why the driver died.
    log="$logdir/${i}_${label}${tag:+_$tag}.log"
    if [ -f "$log" ]; then mv "$log" "$log.$(date +%Y%m%d-%H%M%S)"; fi
    nohup bash -c "$full" > "$log" 2>&1 &
    # Drivers sharing one sqlite file contend while creating their study rows.
    sleep 5
done <<EOF
$cmds
EOF

require_selection "$only"

if [ "$dry" -eq 0 ]; then
    echo
    echo "$n_sub driver(s) running detached (logs: $logdir)."
    echo "Drivers are nohup'd, safe to log out."
    echo "Progress: python3 scripts/experiments/sweep_status.py"
    echo "Drivers:  pgrep -af 'src/train.py' | grep hls4ml"
fi
