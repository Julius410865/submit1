#!/bin/sh
# Competition contract, upscaling track (generative scoring): /bin/sh /app/run.sh INPUT_DIR OUTPUT_DIR
#   - every regular, non-hidden file in INPUT_DIR is one item (named by its sha256, no extension); the hidden file
#     INPUT_DIR/.vidaio-next-upscale-task-<name> holds {"upscale_factor", "target_width", "target_height"};
#   - one MP4 per item into OUTPUT_DIR under the SAME name: H.264, exactly the target size, the input's frame count and rate;
#   - no network, read-only root filesystem (write only under OUTPUT_DIR and /tmp), a fresh sandbox per batch;
#   - a non-zero exit, a timeout or an oversized output directory zeroes the whole batch: this script always exits 0.
# One Python process per batch (app/entry.py) loads every model once, routes each clip (screen / other) and upscales it with a
# time-budgeted fallback chain; afterwards any item still without an output gets a plain Lanczos upscale.
set -u
umask 022
[ "$#" -eq 2 ] || { echo "usage: /app/run.sh INPUT_DIR OUTPUT_DIR" >&2; exit 64; }
input_dir=$1
output_dir=$2
app_dir=${CONTENDER_APP_DIR:-/app}
python=${PYTHON:-/usr/local/bin/python3}
# The sandbox injects no environment variables: set everything the run needs, and keep every cache under /tmp.
# EXTRA_PATH exists only for local tests outside the image (the sandbox sets no variables, so it is empty there).
PATH=${EXTRA_PATH:+$EXTRA_PATH:}/usr/local/bin:/usr/bin:/bin${PATH:+:$PATH}
PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp XDG_CACHE_HOME=/tmp/.cache TORCH_HOME=/tmp/.cache/torch MPLCONFIGDIR=/tmp/.cache/mpl
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DIFFUSERS_OFFLINE=1 TRITON_CACHE_DIR=/tmp/.cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH PYTHONDONTWRITEBYTECODE PYTHONUNBUFFERED HOME XDG_CACHE_HOME TORCH_HOME MPLCONFIGDIR HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY DIFFUSERS_OFFLINE \
       TRITON_CACHE_DIR PYTORCH_CUDA_ALLOC_CONF

# Time: the manifest's batch_timeout_seconds (3600 for this competition) bounds this whole script, model loading included.
BATCH_BUDGET_SECONDS=${BATCH_BUDGET_SECONDS:-3300}   # everything, including the Lanczos safety pass below
PYTHON_SHARE_SECONDS=${PYTHON_SHARE_SECONDS:-3120}   # app/entry.py plans its own work to finish before this
start=$(date +%s)

timeout -k 20 $((PYTHON_SHARE_SECONDS + 60)) "$python" "$app_dir/app/entry.py" "$input_dir" "$output_dir" --deadline $((start + PYTHON_SHARE_SECONDS))
echo "entry.py exit $? after $(( $(date +%s) - start )) s" >&2
rm -f -- "$output_dir"/.partial-* 2>/dev/null

# Safety pass: a plain Lanczos upscale for every item that still has no output (it scores low, but not zero).
for input_path in "$input_dir"/*; do
    [ -f "$input_path" ] || continue
    name=${input_path##*/}
    case "$name" in .*) continue ;; esac
    [ -s "$output_dir/$name" ] && continue
    left=$((BATCH_BUDGET_SECONDS - ($(date +%s) - start)))
    [ "$left" -gt 30 ] || { echo "no time left for the Lanczos fallback of $name" >&2; continue; }
    task="$input_dir/.vidaio-next-upscale-task-$name"
    W=$(sed -n 's/.*"target_width"[^0-9]*\([0-9]*\).*/\1/p' "$task"); H=$(sed -n 's/.*"target_height"[^0-9]*\([0-9]*\).*/\1/p' "$task")
    [ -n "$W" ] && [ -n "$H" ] || { echo "unreadable task for $name" >&2; continue; }
    timeout -k 5 $((left - 10)) ffmpeg -v error -nostdin -y -i "$input_path" \
        -vf "scale=$W:$H:flags=lanczos,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709" \
        -c:v libx264 -preset medium -crf 14 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
        -fps_mode passthrough -an -movflags +faststart -f mp4 "$output_dir/.partial-$name" \
      && mv -f "$output_dir/.partial-$name" "$output_dir/$name" && echo "lanczos fallback $name" >&2
    rm -f -- "$output_dir/.partial-$name" 2>/dev/null
done
echo "batch finished after $(( $(date +%s) - start )) s" >&2
exit 0
